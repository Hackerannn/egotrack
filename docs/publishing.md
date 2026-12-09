# Publishing

## GitHub

GitHub contains source, configuration, tests, small documentation assets, and
the five clean README GIFs. Datasets and generated outputs remain ignored.

```bash
make lint
make test
make validate-results
python scripts/render_demo_previews.py
git push origin main
```

## Hugging Face

Full benchmark artifacts belong in a Hugging Face Dataset repository:

- prepared RGB frames and VISOR masks
- complete experiment outputs
- overlays and per-frame visualization images
- result summaries and checksums
- `README.md` dataset card

Do not put model weights or source videos in the dataset repository.

Create a private repository first because VISOR annotations are CC BY-NC 4.0
and EPIC-KITCHENS RGB frames retain their upstream terms:

```bash
huggingface-cli login
huggingface-cli repo create egotrack-benchmark-v3 \
  --repo-type dataset \
  --private
```

Upload the prepared folder:

```bash
huggingface-cli upload Hackerannn/egotrack-benchmark-v3 \
  /path/to/egotrack-hf-stage . \
  --repo-type dataset
```

The staging folder contains:

```text
README.md
SHA256SUMS
dataset/visor_contact10/
results/experiments_v3/
```

Only make the repository public after confirming that redistribution of the
extracted EPIC-KITCHENS frames is permitted. The GitHub repository can link to
the private or gated Hugging Face repository without redistributing the data.
