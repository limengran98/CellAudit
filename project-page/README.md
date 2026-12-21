# CellDFR project page

The public site is a static page in [dist/index.html](dist/index.html). All styling and diagrams are embedded. The model comparison uses native radio buttons and works without JavaScript. The optional copy button uses the browser clipboard on secure origins.

From the repository root, preview the site locally with

```bash
python -m http.server 4173 --bind 127.0.0.1 --directory project-page/dist
```

Open [the local preview](http://127.0.0.1:4173/) and switch between the two models with the mouse or arrow keys. The diagram illustrates the one-key attention mechanism in the [BBBC047 program](../programs/bbbc047/predictor.py) and how to test a correction. It shows no experimental measurements. The CPU demo uses synthetic data.

The [Pages workflow](../.github/workflows/project-page.yml) publishes the contents of `dist/`. Keep links to the [CellDFR repository](https://github.com/limengran98/CellDFR) and its documentation in sync with the repository structure.
