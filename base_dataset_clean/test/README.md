# Test photos

Put new photos from another visit in `base_dataset/test/<class>/`.

Do not copy train or val frames into this folder. Do not move test photos into `train/` or `val/`.

Score them with:

```bash
/home/jpty/Downloads/ChulaModel/.venv/bin/python /home/jpty/Downloads/ChulaModel/score_test.py
```

If these class folders are empty, the scorer reports that there are no test images yet and exits.
