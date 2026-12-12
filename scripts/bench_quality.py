"""Paired quality checks with local AirMind weights. Generated answers are never executed."""
import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from bench_startup import parse_rates, power_state, run_chat
from bench_suite import order


POSITIONS = (5, 25, 50, 75, 95)


class Task(NamedTuple):
    name: str
    prompt: str
    expected: str
    tokens: int = 128
    length: int = 0


def retrieval(length, seed):
    # The Qwen4 --no-think template plus instructions costs 101 tokens.
    # Numeric IDs use one token per digit, so each record is exactly 19.
    count, pad = divmod(length - 101, 19)
    rng = random.Random(seed)
    ids = rng.sample(range(100000, 1000000), 2 * count)
    keys, values = ids[:count], ids[count:]
    indices = [count * percent // 100 for percent in POSITIONS]
    prompt = 'Read the shipment register. Each depot appears once.\n'
    prompt += ''.join(f'Depot {k} | parcel {v}\n' for k, v in zip(keys, values))
    prompt += 'word ' * pad + 'Find the parcel numbers for these depots in this order: '
    prompt += ', '.join(str(keys[i]) for i in indices)
    prompt += '. Return only their six-digit numbers, comma separated. No other text.'
    expected = ','.join(str(values[i]) for i in indices)
    return Task(f'recall-{length}-{seed}', prompt, expected, 96, length)


def short_tasks():
    # Keep reference answers independent of model outputs. Never execute generated code.
    math = [
        ('37 * 48 - 29 * 17 = ?', 37 * 48 - 29 * 17),
        ('7^81 modulo 13?', pow(7, 81, 13)),
        ('先涨价25%，再降价20%，最后打九折，现价360元。原价多少元？', 400),
        ('A tank fills in 12 hours and drains in 18. Hours to fill with both open?', 36),
        ('How many distinct permutations of BANANA are there?', 60),
        ('How many trailing zeros are in 125 factorial?', 31),
    ]
    logic = [
        ('小明排队从前数第17，从后数第23。队列共几人？', 39),
        ('Today is Wednesday. What weekday is it in 100 days? Monday=1 to Sunday=7.', 5),
        ('甲比乙大，丙比甲小但比丁大，乙比丁小。比丙大的人有几个？', 1),
        ('Four books A,B,C,D in a row. A must be immediately left of B. How many orders?', 6),
        ('Draw socks blindly from 20 each of 4 colors. Minimum draws to guarantee 3 of one color?', 9),
        ('所有蓝球都重。没有重球是空心的。蓝色空心球最多有几个？', 0),
    ]
    for category, questions in [('math', math), ('logic', logic)]:
        for i, (question, expected) in enumerate(questions):
            yield Task(f'{category}-{i}', question + '\nReply with the integer only.', str(expected), 256)
    expressions = [
        ('list(range(11))[8:1:-3]', [8, 5, 2]),
        ('len({True, 1, 1.0, False, 0, 2})', 3),
        ('(-17 // 5, -17 % 5)', (-4, 3)),
        ('"ababa".count("aba")', 1),
        ('sorted([13,20,31,4,22], key=lambda x:x%10)', [20, 31, 22, 13, 4]),
        ('[(i,j) for i in range(3) for j in range(i)]', [(1, 0), (2, 0), (2, 1)]),
    ]
    for i, (expression, expected) in enumerate(expressions):
        yield Task(f'python-{i}', 'Output only the Python 3 repr of the result: ' + expression, repr(expected), 256)
    instructions = [
        ('仅输出第二个和倒数第二个词，用斜杠连接：海风 暮色 星光 晨雾 秋雨', '暮色/晨雾'),
        ('Output only the unique even numbers from 8,4,5,8,0,7 in ascending order, joined by colons.', '0:4:8'),
        ('按字典序排列以下ASCII字符串，只输出逗号分隔的结果，不加空格：b2 a10 a2 b10', 'a10,a2,b10,b2'),
        ('Return only minified JSON with keys in order id,ok,items. id is the string 007, ok is false, items is an empty list.', '{"id":"007","ok":false,"items":[]}'),
        ('Output only the first 8 prime numbers as a compact JSON array without whitespace or Markdown.', '[2,3,5,7,11,13,17,19]'),
        ('Replace every lowercase x with 0. Return only the result: xXx-34x', '0X0-340'),
    ]
    for i, (prompt, expected) in enumerate(instructions):
        yield Task(f'format-{i}', prompt, expected)


def grade(task, text):
    answer = text.strip()
    if task.length:
        # Preserve position: missing, reordered and extra IDs must not pass.
        parts = [v.strip() for v in answer.split(',')]
        wanted = task.expected.split(',')
        hits = [i < len(parts) and parts[i] == value for i, value in enumerate(wanted)]
        return parts == wanted, hits
    return answer == task.expected, []


def answer_value(task, text):
    """Secondary check: only score an explicit final value. None means review manually."""
    if not task.name.startswith(('math-', 'logic-', 'python-')):
        return None
    # Do not count numbers from workings, or answers inside an unfinished thought.
    final = text.rsplit('</think>', 1)[-1].strip()
    if '<think>' in final or not final:
        return None
    lines = [line.strip() for line in final.splitlines() if line.strip() and not line.strip().startswith('```')]
    if not lines:
        return None
    tail = lines[-1].strip('`*$ ').strip()
    tail = re.sub(r'^(?:Answer|Result|答案)\s*[:：]\s*', '', tail, flags=re.I).strip('`* ')
    if task.name.startswith('python-'):
        # All references are integers, lists or tuples. Never eval model output.
        if not re.fullmatch(r'[-0-9,()\[\] ]+', tail):
            return None
        return tail.replace(' ', '') == task.expected.replace(' ', '')
    match = re.fullmatch(r'(-?\d+)[.。]?', tail)
    if not match:
        return None
    return match[1] == task.expected


def measure(binary, model, task, spec):
    ctx = max(8192, task.length + 512)
    cmd = ['/usr/bin/time', '-l', binary, 'chat', '-m', model, '--no-think',
           '--spec' if spec else '--no-spec', '--temp', '0', '--seed', '42',
           '-c', str(ctx), '-n', str(task.tokens), '-p', task.prompt]
    deadline = time.monotonic() + 180
    while True:
        before = power_state()
        if before == ('cool', False):
            break
        if before[1] or time.monotonic() >= deadline:
            raise SystemExit(f'Cannot start from Cool with Low Power Mode off: {before}')
        time.sleep(2)
    events = [before]
    stop = threading.Event()

    def monitor():
        while not stop.wait(2):
            events.append(power_state())

    with ThreadPoolExecutor(max_workers=1) as pool:
        watcher = pool.submit(monitor)
        try:
            latency, raw, log = run_chat(cmd)
        finally:
            stop.set()
        watcher.result()
    events.append(power_state())
    _, n, wall, gpu = parse_rates(log)
    if task.length and n != task.length:
        raise SystemExit(f'{task.name}: expected {task.length} tokens, got {n}')
    if ('[airmind-dflash2] Loaded' in log) != spec or f'ctx={ctx},' not in log:
        raise SystemExit(f'{task.name}: unexpected DFlash2 state or context size')
    count = re.search(r'Decode: (\d+) tok', log)
    peak = re.search(r'(\d+)\s+maximum resident set size', log)
    if not count or not peak:
        raise SystemExit(f'{task.name}: missing decode or macOS RSS statistics')
    generated, rss = int(count[1]), int(peak[1])
    text = raw.decode(errors='replace').strip()
    passed, hits = grade(task, text)
    return dict(case=task.name, spec=spec, prompt_tokens=n, generated=generated,
                at_limit=generated == task.tokens, expected=task.expected, answer=text,
                passed=passed, value_match=answer_value(task, text) if generated < task.tokens else None,
                hits=hits, first_byte_ms=round(latency, 2), prefill=wall,
                gpu_prefill=gpu, rss_mib=round(rss / 2**20, 2),
                sha256=hashlib.sha256(raw).hexdigest(), ctx=ctx, budget=task.tokens,
                states=sorted(set(s for s, _ in events)), low_power=any(low for _, low in events))


def run(args, output):
    def tasks():
        if args.short:
            yield from short_tasks()
        for size in args.recall:
            for seed in args.seeds:
                yield retrieval(size * 1024, seed)

    modes = [False, True] if args.mode == 'both' else [args.mode == 'spec']
    baseline = args.binaries[0]
    regressions = []
    plain = {}
    for spec in modes:
        scores = dict.fromkeys(args.binaries, 0)
        total = 0
        for task in tasks():
            pair = {}
            for binary in order(args.binaries, total):
                row = measure(binary, args.model, task, spec)
                row['build'] = args.binaries.index(binary)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                if row['low_power'] or set(row['states']) - {'cool', 'warm'}:
                    raise SystemExit(f'{task.name}: check power state before resuming')
                pair[binary] = row
                scores[binary] += int(row['passed'])
            ref = pair[baseline]
            for binary in args.binaries:
                row = pair[binary]
                if row['prompt_tokens'] != ref['prompt_tokens']:
                    raise SystemExit(f'{task.name}: token counts differ between builds')
                lost = [p for p, a, b in zip(POSITIONS, ref['hits'], row['hits']) if a and not b]
                value = row['value_match']
                value_lost = ref['value_match'] is True and value is False
                if (ref['passed'] and not row['passed']) or value_lost or lost:
                    regressions.append((task.name, spec, row['build'], lost))
                status = 'pass' if row['passed'] else 'miss'
                if value is not None:
                    status += ' value=' + ('correct' if value else 'wrong')
                if args.mode == 'both':
                    key = (binary, task.name)
                    if not spec:
                        plain[key] = (row['sha256'], value)
                    elif row['sha256'] != plain[key][0]:
                        status += ' (differs from plain)'
                        if plain[key][1] is True and value is False:
                            status += ' WARNING: plain value was correct'
                if row['at_limit']:
                    status += ' (at token limit)'
                if row['hits']:
                    status += f" {sum(row['hits'])}/5"
                print(f"{task.name} spec={spec} build={row['build']} {status}", flush=True)
            total += 1
        for i, binary in enumerate(args.binaries):
            print(f'spec={spec} build={i}: {scores[binary]}/{total} tasks passed', flush=True)
    if regressions:
        raise SystemExit(f'Baseline passes lost (case, spec, build, lost positions %): {regressions}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binaries', nargs='+', help='first binary is the reference, numbered 0')
    parser.add_argument('--model', required=True, help='local GGUF or directory')
    parser.add_argument('--jsonl', required=True, help='new file; includes raw answers, not local paths')
    parser.add_argument('--mode', choices=['spec', 'plain', 'both'], default='spec')
    parser.add_argument('--short', action='store_true', help='24 exact-answer tasks')
    parser.add_argument('--recall', nargs='+', type=int, choices=[2, 4, 8, 16, 32, 64, 128], default=[],
                        help='input lengths in multiples of 1024 tokens')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42], help='shipment register seeds')
    args = parser.parse_args()
    if not args.short and not args.recall:
        parser.error('choose --short and/or --recall')
    if any(len(set(items)) != len(items) for items in (args.binaries, args.recall, args.seeds)):
        parser.error('use distinct binaries, lengths and seeds')
    if os.environ.get('AIRMIND_CHECK_NUMERICS') == '1':
        parser.error('disable numerical probes during comparisons')
    with open(args.jsonl, 'x', encoding='utf-8') as output:
        run(args, output)


if __name__ == '__main__':
    main()
