# RheoDrop — PTE2026

Dépôt de travail (Université Grenoble Alpes) pour le projet **RheoDrop**.

## Contenu

- `vademecum_rheodrop.tex` : document LaTeX (vademecum)
- `references.bib` : bibliographie
- `encapsulation_HP.ipynb` : notebook (encapsulation / HP)
- `code/rheodrop_calculator.ipynb` : calculateur CIJ / Rayleigh–Plateau / adimensionnels
- `CPSC_542F_Notes/` : notes de cours associées

## Ouvrir dans Colab

- Notebook principal : `code/rheodrop_calculator.ipynb`

## Compiler le PDF (local)

Si `latexmk` est installé :

```bash
latexmk -pdf vademecum_rheodrop.tex
```

## Convention Git

Les artefacts de compilation LaTeX et les checkpoints Jupyter sont ignorés via `.gitignore`.
