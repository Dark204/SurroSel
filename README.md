# SurroSel

SurroSel selects a budgeted set of surrogate mutants and assigns each target to a selected representative before seeing the target test outcomes. SurroSel learns directed risks. SurroSel-0 estimates them analytically and needs no training or encoder.

## Environment and data

Run from this directory with Python 3.12, Git, Git LFS, and `svnlook` (for Chart). Install the core dependencies with `python -m pip install -r requirements.txt`. For the learned Java methods and Static-FL, also install `python -m pip install torch==2.8.0 transformers==4.57.3`. The first encoding run fetches [UniXcoder](https://huggingface.co/microsoft/unixcoder-base). Pass `--encoder PATH` for a local copy.

Place the public inputs alongside this repository. No datasets or weights are bundled.

- [Laurent et al., Major and PIT](https://github.com/ComplexSoftwareLab/MUTATION_2022_Revisiting/tree/731f4832a0da0fd0f662332b5f823b4b92cfa6fa) supplies the kill maps, suite rosters and triggering tests. Use Git LFS to obtain the archives.
- [Defects4J 3.0.1](https://github.com/rjust/defects4j/tree/v3.0.1) supplies fixed revisions and developer triggers. Follow its installation instructions, including `./init.sh`, in `../defects4j`.
- [Cerebro replication package](https://github.com/garghub/Cerebro/tree/d726a8d2391e4fa4797f283cf1595e9b9a66879e/dataset) supplies source, mutant metadata and root labels for Java and C. It is needed only for the Cerebro runs.

```sh
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout https://github.com/ComplexSoftwareLab/MUTATION_2022_Revisiting.git ../laurent
git -C ../laurent sparse-checkout set merged_valid_maps important_log_files MAJOR_suites_test_methods triggering_tests csv_data
GIT_LFS_SKIP_SMUDGE=1 git -C ../laurent checkout --detach 731f4832a0da0fd0f662332b5f823b4b92cfa6fa
git -C ../laurent lfs pull -I 'merged_valid_maps/MAJOR_valid_maps.tar.xz,merged_valid_maps/PIT_valid_maps.tar.xz'
tar -xJf ../laurent/merged_valid_maps/MAJOR_valid_maps.tar.xz -C ../laurent/merged_valid_maps
tar -xJf ../laurent/merged_valid_maps/PIT_valid_maps.tar.xz -C ../laurent/merged_valid_maps

git clone --branch v3.0.1 https://github.com/rjust/defects4j.git ../defects4j
(cd ../defects4j && ./init.sh)
git clone -c core.autocrlf=false https://github.com/garghub/Cerebro.git ../cerebro
git -C ../cerebro checkout --detach d726a8d2391e4fa4797f283cf1595e9b9a66879e
```

## Quick check

With Major and Defects4J installed, run one defect without PyTorch or training.

```sh
python prepare.py major --laurent ../laurent --defects4j ../defects4j --case Cli-40 --no-encoder --out ../demo
python run.py major --data ../demo --case Cli-40 --methods SurroSel-0 --out ../demo/quick.csv
python score.py ../demo/quick.csv
```

## Full evaluation

```sh
python prepare.py major --laurent ../laurent --defects4j ../defects4j --with-pit --out ../data
python prepare.py cerebro_java --cerebro ../cerebro --out ../data
python prepare.py cerebro_c --cerebro ../cerebro --out ../data
for domain in major pit cerebro_java cerebro_c; do
  python run.py "$domain" --data ../data --out "../results/$domain.csv"
  python score.py "../results/$domain.csv" > "../results/$domain-macro.csv"
done
```

Major uses the 337 defects in `important_log_files/valid_bugs` and holds out one project at a time. PIT and Cerebro use only Cli, Csv, Codec and Gson from Major for training. C uses shared features. Prepare the full Major corpus before running these comparisons. Use `run.py --help` to restrict methods, budgets or evaluation subjects.

`surrosel.py` implements selection, assignments, ten baselines and the ablations. `run.py` fixes decisions before scoring each case. `score.py` averages random draws, views, defects and projects in that order. Costs and rates are fractions. Lower loss is better. Higher SMS, FRR and root recall are better. Cerebro supports root recall only.

The reference implementation uses CPU LightGBM inference and CUDA for encoding when available. Large cases use quadratic scratch space beside the output CSV. Floating-point results can vary with hardware and encoder batch composition.
