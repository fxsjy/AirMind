"""Compare local Metal builds on fixed prompts. Requires macOS and local weights."""

import argparse
import csv
import hashlib
import os
import re
import statistics
import time
from typing import NamedTuple

from bench_startup import parse_rates, power_state, run_chat


class Case(NamedTuple):
    prompt: str
    tokens: int
    ctx: int = 8192
    spec: bool = True
    temperature: str = '0'
    expected_prompt: int = 0


PYTHON = 'Write a clean Python function implementing binary search with docstring and type hints.'
MIXED = '写一个 Python 函数合并重叠区间，添加详细的中文注释。'
# Generated fixture, independent of the source tree being benchmarked.
COPY = 'Output exactly this Zig code, preserving formatting. Output only the code:\n' + ''.join(
    f'pub const channel_{i} = Channel{{ .id = {i}, .capacity = {64 * (i + 1)} }};\n'
    for i in range(20)
)


def prefill(size):
    # Qwen4 chat template: 25 tokens of framing and 18 per sentence. Always
    # record the actual tokenizer count, not just the requested workload size.
    repeats, tail = divmod(size - 25, 18)
    sentence = 'The AirMind Metal inference engine runs locally on Apple Silicon Macs with zero external dependencies. '
    return Case(sentence * repeats + 'word ' * tail, 8 if size < 8192 else 128, max(8192, size + 512),
                expected_prompt=size)


CASES = {
    'startup': Case(PYTHON, 8, 0), 'fixed': Case(PYTHON, 8),
    'python': Case(PYTHON, 192), 'plain': Case(PYTHON, 192, spec=False),
    'chinese': Case('用中文解释为什么天空是蓝色的，分三段说明。', 192),
    'yaml': Case('Write a minimal GitHub Actions workflow YAML for a Zig 0.17 project.', 192),
    'csv': Case('Print a CSV table of the numbers from 1 to 100 with their squares and cubes, without commentary.', 192),
    'primes': Case('Output a JSON array of the first 100 prime numbers. No explanation.', 192),
    'copy': Case(COPY, 256), 'mixed': Case(MIXED, 192),
    'mixed-plain': Case(MIXED, 192, spec=False), 'sample': Case(PYTHON, 128, temperature='0.6'),
    'p8k-plain': prefill(8192)._replace(spec=False),
    **{f'p{k}k': prefill(1024 * k) for k in (1, 2, 4, 8, 32, 64, 128)},
}
DEFAULT = ['startup', 'fixed', 'python', 'plain', 'chinese', 'csv', 'copy', 'p2k']


def order(binaries, index):
    # Reverse pairs and rotate triples to balance first/last position.
    offset = index % len(binaries)
    return binaries[offset:] + binaries[:offset]


def sample(binary, model, case):
    command = ['/usr/bin/time', '-l', binary, 'chat', '-m', model, '--no-think',
               '--spec' if case.spec else '--no-spec', '--temp', case.temperature,
               '--seed', '42', '-n', str(case.tokens), '-p', case.prompt]
    if case.ctx:
        command.extend(['-c', str(case.ctx)])
    latency, output, log = run_chat(command)
    decode, count, wall, gpu = parse_rates(log)
    if ('[airmind-dflash2] Loaded' in log) != case.spec:
        raise SystemExit(f'Unexpected DFlash2 state for {binary}:\n{log}')

    def number(pattern):
        match = re.search(pattern, log)
        if not match:
            raise SystemExit(f'Missing {pattern} for {binary}:\n{log}')
        return int(match[1])

    ctx = number(r'ctx=(\d+)')
    if case.ctx and case.ctx != ctx:
        raise SystemExit(f'Context mismatch: requested {case.ctx}, got {ctx}')
    if case.expected_prompt and count != case.expected_prompt:
        raise SystemExit(f'Prompt has {count} tokens instead of {case.expected_prompt}')
    generated = number(r'Decode: (\d+) tok')
    if generated > 1 and decode is None:
        raise SystemExit(f'Missing decode rate for {binary}:\n{log}')
    history = re.search(r'History drafts: (\d+)/', log)
    return dict(binary=binary, model=model, ctx=ctx, prompt_tokens=count,
                generated=generated, first_byte_ms=round(latency, 2),
                prefill=wall, gpu_prefill=gpu, decode=decode,
                rss_mib=round(number(r'(\d+)\s+maximum resident set size') / 2**20, 2),
                history_cycles=int(history[1]) if history else 0,
                sha256=hashlib.sha256(output).hexdigest())


def run(args, file):
    writer = None
    differences = []
    warmup = CASES['fixed']._replace(spec=any(CASES[name].spec for name in args.cases))
    for name in ['warmup'] + args.cases:
        rows = []
        case = warmup if name == 'warmup' else CASES[name]
        for i in range(1 if name == 'warmup' else args.rounds):
            for binary in order(args.binaries, i):
                if args.rest:
                    time.sleep(args.rest)
                before = power_state()
                if before != ('cool', False):
                    raise SystemExit(f'{name}: power state {before}; cool down before resuming')
                row = sample(binary, args.model, case)
                after = power_state()
                if after != before:
                    raise SystemExit(f'{name}: power changed to {after}; discard this case and repeat')
                if name == 'warmup':
                    continue
                row.update(case=name, round=i + 1)
                rows.append(row)
                print(f"{name} {i + 1} {binary}: {row['first_byte_ms']} ms, "
                      f"prefill {row['prefill']}, decode {row['decode']}, {row['sha256'][:10]}", flush=True)
        if not rows:
            continue
        equal = len({(r['sha256'], r['prompt_tokens'], r['generated']) for r in rows}) == 1
        for row in rows:
            row['comparable'] = equal
        if file:
            if not writer:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            file.flush()
        if not equal:
            differences.append(name)
            print(f'{name}: output or token counts differ; no speed comparison', flush=True)
            continue
        for binary in args.binaries:
            group = [r for r in rows if r['binary'] == binary]
            metrics = ('first_byte_ms', 'prefill', 'gpu_prefill', 'decode', 'rss_mib')
            summary = ' '.join(f'{k}={statistics.median(r[k] for r in group):.2f}'
                               for k in metrics if group[0][k] is not None)
            print(f'{name} median {binary}: {summary}', flush=True)
    if differences:
        raise SystemExit('Non-comparable cases: ' + ', '.join(differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binaries', nargs='+', help='one or more AirMind executables')
    parser.add_argument('--model', required=True, help='local GGUF or directory')
    parser.add_argument('--cases', nargs='+', choices=CASES, default=DEFAULT)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--rest', type=int, default=2, help='seconds between processes')
    parser.add_argument('--csv', help='write samples to a new file, including non-comparable cases')
    args = parser.parse_args()
    if args.rounds < 1 or args.rest < 0 or len(set(args.binaries)) != len(args.binaries):
        parser.error('use distinct binaries, positive rounds and nonnegative rest')
    if os.environ.get('AIRMIND_CHECK_NUMERICS') == '1':
        parser.error('disable AIRMIND_CHECK_NUMERICS for timed runs')
    if args.csv:
        with open(args.csv, 'x', newline='', encoding='utf-8') as file:
            run(args, file)
    else:
        run(args, None)


if __name__ == '__main__':
    main()
