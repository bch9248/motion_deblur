# Put your self-collected photos here

Name each sign `NN_sharp.jpg` plus one or more blurred shots of the same sign:

```
01_sharp.jpg   01_walk.jpg   01_run.jpg
02_sharp.jpg   02_blur.jpg
...
20_sharp.jpg   20_blur.jpg
```

* `NN` = sign id (01..20), the same for the sharp reference and its blurred shots.
* Suffix `sharp` = standing still (the reference). Any other suffix (`blur`, `walk`, `run`, ...)
  is a blurred shot, and the suffix is used as the blur-level tag in the results.
* JPG / PNG / HEIC all work. Don't crop, rotate or edit them; the script handles EXIF rotation.

Then run:

```bash
python scripts/preprocess_self_collected.py
```
