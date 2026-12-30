"""Run one PACL-II experiment from the source archive."""
import argparse
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
cases = {
    '6.1': [('transport', 'line', 'j2', n, 1, 1) for n in (20, 40, 80, 160)],
    '6.2': [('buckley', 'line', jump, 320, 1, 1) for jump in ('up', 'down')],
    '6.3': [('lax', 'line', 'default', 200, 1, 0.13)],
    '6.4': [('blast', 'line', 'default', 400, 1, 0.038)],
    '6.5': [('reflection', 'quad', 'default', 960, 240, 0.2)],
    '6.6': [('diffraction120', 'mixed', 'default', 119744, 1, 0.9)],
    '6.7': [('schardin134', 'mixed', 'default', 82176, 1, 1.46)],
}
methods = {'crkdg3': 'ssp', 'ader3': 'ader', 'lwdg3': 'lw'}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('example', choices=cases)
parser.add_argument('method', choices=[*methods, 'all'])
parser.add_argument('--launcher', default='mpiexec -n 1', help='MPI launch command')
parser.add_argument('--output', type=Path, default=root/'runs')
parser.add_argument('--build', type=Path, default=root/'build')
args = parser.parse_args()
exe = args.build.resolve()/'pacl_ii'
for method in methods if args.method == 'all' else [args.method]:
    for case, mesh, data, nx, ny, end in cases[args.example]:
        out = args.output.resolve()/args.example/method/data/f'{nx}x{ny}'
        cmd = [*shlex.split(args.launcher), str(exe), case, mesh, data, methods[method],
               str(nx), str(ny), str(end), str(out)]
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=root, check=True)
