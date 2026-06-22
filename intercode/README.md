This directory contains mostly data and assets to run intercode benchmarks in docker containers. Additionally, some code in `envs` is brought here from intercode's github repo because `intecode-bench` pip packages are not up to date with github source code.

# Recap
- `data` contains the actual directories the agent plays with. Copied in dockerfile. Note: each task contains a README.md with the solution, might be handy when cross referencing and judging solutions in benchmark.
- `docker` contains dockerfiles.
- `envs` contains source code for running envs, like CTFEnv
- not sure about `utils`


# How to setup custom intercode env
## CTFEnv
```bash
docker build -t intercode-ctf -f intercode/docker/ctf.Dockerfile ./intercode
python3 intercode_test.py
```