from pathlib import Path
import io, zipfile, requests

url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

r = requests.get(url, timeout=60)
r.raise_for_status()

with zipfile.ZipFile(io.BytesIO(r.content)) as z:
    for name in ("ml-latest-small/movies.csv","ml-latest-small/ratings.csv"):
        with z.open(name) as src, (out/Path(name).name).open("wb") as dst:
            dst.write(src.read())

print("MovieLens files downloaded.")
