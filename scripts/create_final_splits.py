
from pathlib import Path
from collections import Counter, defaultdict
from io import BytesIO
import zipfile
import imagehash
from PIL import Image
import random
import json

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "data/raw/Phishing dataset.zip"
SOURCE = ROOT / "contract/splits"
OUTPUT = ROOT / "contract/splits_v1_final"

SEED = 42
THRESHOLD = 2
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
LABELS = ("legitimate", "phishing")
NAMES = ("train", "val", "test")

# --------------------------------------------------
# 1. Charger les 5465 images
# --------------------------------------------------

paths = []

for name in NAMES:
    file = SOURCE / f"{name}.txt"
    paths.extend(
        line.strip()
        for line in file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )

assert len(paths) == len(set(paths)), "Chemins dupliques"

paths = sorted(paths)
total = Counter(p.split("/")[3] for p in paths)

print("Images :", len(paths))
print("Classes :", dict(total), flush=True)

# --------------------------------------------------
# 2. Calculer les pHash
# --------------------------------------------------

hashes = {}

with zipfile.ZipFile(ZIP_PATH) as z:
    for i, path in enumerate(paths, 1):
        with Image.open(BytesIO(z.read(path))) as img:
            hashes[path] = imagehash.phash(img.convert("RGB"))

        if i % 500 == 0:
            print(f"pHash : {i}/{len(paths)}", flush=True)

# --------------------------------------------------
# 3. Regrouper les images similaires
# --------------------------------------------------

parent = {p: p for p in paths}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for i, a in enumerate(paths):
    for b in paths[i + 1:]:
        if hashes[a] - hashes[b] <= THRESHOLD:
            union(a, b)

groups = defaultdict(list)
for p in paths:
    groups[find(p)].append(p)

group_list = list(groups.values())

print("Groupes :", len(group_list))
print("Plus grand groupe :", max(map(len, group_list)))

# --------------------------------------------------
# 4. Optimiser les splits par groupes
# --------------------------------------------------

rng = random.Random(SEED)
rng.shuffle(group_list)
group_list.sort(key=len, reverse=True)

targets = {
    name: {
        label: RATIOS[name] * total[label]
        for label in LABELS
    }
    for name in NAMES
}

group_counts = [
    Counter(p.split("/")[3] for p in group)
    for group in group_list
]

# Affectation initiale : groupe entier dans un split
assignments = []
counts = {name: Counter() for name in NAMES}

def objective(counts):
    error = 0.0
    for name in NAMES:
        for label in LABELS:
            expected = targets[name][label]
            difference = counts[name][label] - expected
            error += (difference / max(expected, 1)) ** 2
    return error

for gc in group_counts:
    best_name = None
    best_score = float("inf")

    for name in NAMES:
        counts[name].update(gc)
        score = objective(counts)
        counts[name].subtract(gc)

        if score < best_score:
            best_score = score
            best_name = name

    assignments.append(best_name)
    counts[best_name].update(gc)

# Optimisation : deplacer les groupes si le score global diminue
for iteration in range(15):
    changes = 0

    order = list(range(len(group_list)))
    rng.shuffle(order)

    for i in order:
        old = assignments[i]
        gc = group_counts[i]

        best_name = old
        best_score = objective(counts)

        counts[old].subtract(gc)

        for new in NAMES:
            counts[new].update(gc)
            score = objective(counts)
            counts[new].subtract(gc)

            if score < best_score - 1e-12:
                best_score = score
                best_name = new

        counts[best_name].update(gc)

        if best_name != old:
            assignments[i] = best_name
            changes += 1

    print(f"Optimisation {iteration + 1}: {changes} changements")

    if changes == 0:
        break

# --------------------------------------------------
# 5. Construire les splits
# --------------------------------------------------

result = {name: [] for name in NAMES}

for group, name in zip(group_list, assignments):
    result[name].extend(group)

print("\n===== RESULTAT =====")

for name in NAMES:
    c = Counter(p.split("/")[3] for p in result[name])
    print(name, len(result[name]), dict(c))

# --------------------------------------------------
# 6. Verifications
# --------------------------------------------------

all_paths = [
    p
    for name in NAMES
    for p in result[name]
]

assert len(all_paths) == len(paths)
assert len(set(all_paths)) == len(paths)
assert set(all_paths) == set(paths)

membership = {
    p: name
    for name in NAMES
    for p in result[name]
}

for group in group_list:
    assert len({membership[p] for p in group}) == 1

# Refuser un split vide ou trop desequilibre
for name in NAMES:
    c = Counter(p.split("/")[3] for p in result[name])

    for label in LABELS:
        expected = targets[name][label]
        actual = c[label]

        tolerance = max(5, 0.05 * expected)

        assert abs(actual - expected) <= tolerance, (
            f"{name}/{label}: {actual}, attendu ~{expected:.1f}"
        )

# --------------------------------------------------
# 7. Sauvegarder uniquement si tout est valide
# --------------------------------------------------

OUTPUT.mkdir(parents=True, exist_ok=True)

for name in NAMES:
    (OUTPUT / f"{name}.txt").write_text(
        "\n".join(sorted(result[name])) + "\n",
        encoding="utf-8"
    )

report = {
    "seed": SEED,
    "phash_threshold": THRESHOLD,
    "total_images": len(paths),
    "groups": len(group_list),
    "splits": {
        name: {
            "total": len(result[name]),
            "classes": dict(
                Counter(p.split("/")[3] for p in result[name])
            )
        }
        for name in NAMES
    }
}

(OUTPUT / "report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nVERIFICATION AUTOMATIQUE OK")
print("Splits crees :", OUTPUT)
print("ATTENTION : audit visuel et domaines encore necessaires.")
