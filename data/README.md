# Data

This project uses **MovieLens 1M** from GroupLens Research: 1,000,209 ratings (1 to 5 stars)
of 3,706 movies by 6,040 users, collected between April 2000 and February 2003, with each
user's gender, age group and occupation.

The GroupLens licence allows research use but **does not allow redistribution**, so the files
are not in this repository. Fetch them with:

```bash
python -m movierec download   # or: make data
```

This downloads `ml-1m.zip` from `https://files.grouplens.org/datasets/movielens/`, checks its
MD5 (`c4d9eecfca2ab87c1945afe126590906`) and SHA-256 before extracting anything, and unpacks
it to `data/raw/ml-1m/`. Every command that needs the data also downloads it on first use.
To keep the data elsewhere, set `MOVIEREC_DATA_DIR`.

Please cite the dataset if you use it:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
> *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19.
> https://doi.org/10.1145/2827872

GroupLens does not endorse this project.
