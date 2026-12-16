# Data

The dataset is not stored in this repository. On Kaggle, attach
[`paultimothymooney/chest-xray-pneumonia`](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
to the notebook. To run locally:

```bash
kaggle datasets download paultimothymooney/chest-xray-pneumonia --unzip -p data/
python -m medscreen run
```

Any folder depth works: the loader searches `data/` for `train/` and `test/` folders that contain `NORMAL/` and
`PNEUMONIA/`.

Source: Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning",
*Cell* 172(5), 2018, [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010). Licence: CC BY 4.0.
