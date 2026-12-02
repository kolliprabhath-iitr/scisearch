import pathlib
import urllib.request
import zipfile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
dest = pathlib.Path("data")
dest.mkdir(exist_ok=True)
zip_path = dest / "scifact.zip"

if (dest / "scifact").exists():
    print("Dataset already extracted.")
else:
    if not zip_path.exists():
        print("Downloading SciFact...")
        try:
            urllib.request.urlretrieve(URL, zip_path)
        except Exception as e:
            raise SystemExit(
                f"Download failed ({e}).\n"
                f"Download the file in your browser from:\n{URL}\n"
                f"and save it as {zip_path}, then run this script again."
            )
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    print("Done:", dest / "scifact")