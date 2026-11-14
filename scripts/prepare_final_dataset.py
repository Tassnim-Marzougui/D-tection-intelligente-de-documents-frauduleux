
from pathlib import Path
from collections import Counter, defaultdict
from io import BytesIO
from PIL import Image
import zipfile
import imagehash
import random
import csv

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

ZIP = ROOT / "data/raw/Phishing dataset.zip"
SPLITS = ROOT / "contract/splits"
OUTPUT = ROOT / "contract/splits_v1_candidate"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
PHASH_THRESHOLD = 2

NAMES = ("train", "val", "test")

RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

LABELS = ("legitimate", "phishing")

# ==========================================================
# 2. CHARGER LES IMAGES
# ==========================================================

paths = []

for name in NAMES:
    split_file = SPLITS / f"{name}.txt"

    fichiers = [
        line.strip()
        for line in split_file.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    paths.extend(fichiers)

if len(paths) != len(set(paths)):
    raise ValueError("Doublons dans les fichiers de splits !")

print("Images initiales :", len(paths), flush=True)

total = Counter(
    path.split("/")[3]
    for path in paths
)

print("Repartition initiale :", dict(total))

# ==========================================================
# 3. CALCULER LES PHASH
# ==========================================================

hashes = {}

with zipfile.ZipFile(ZIP) as z:

    for i, path in enumerate(paths, 1):

        with Image.open(BytesIO(z.read(path))) as img:
            hashes[path] = imagehash.phash(
                img.convert("RGB")
            )

        if i % 500 == 0:
            print(
                f"Analyse : {i}/{len(paths)}",
                flush=True
            )

print("Calcul pHash termine.")

# ==========================================================
# 4. IDENTIFIER LES IMAGES SUSPECTES
# ==========================================================

by_hash = defaultdict(list)

for path, h in hashes.items():
    by_hash[str(h)].append(path)

suspects = set()

for group in by_hash.values():

    if len(group) >= 3:
        suspects.update(group)

suspect_file = OUTPUT / "images_a_verifier.txt"

suspect_file.write_text(
    "\n".join(sorted(suspects)) + "\n",
    encoding="utf-8"
)

print("Images a verifier :", len(suspects))

# ==========================================================
# 5. REGROUPER LES IMAGES SIMILAIRES
# ==========================================================

parent = {path: path for path in paths}


def find(x):

    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]

    return x


def union(a, b):

    ra = find(a)
    rb = find(b)

    if ra != rb:
        parent[rb] = ra


print("Regroupement des images similaires...", flush=True)

for i, a in enumerate(paths):

    for b in paths[i + 1:]:

        distance = hashes[a] - hashes[b]

        if distance <= PHASH_THRESHOLD:
            union(a, b)

groups = defaultdict(list)

for path in paths:
    groups[find(path)].append(path)

print("Groupes visuels :", len(groups), flush=True)

print(
    "Plus grand groupe :",
    max(len(group) for group in groups.values())
)

# ==========================================================
# 6. PREPARER LES GROUPES
# ==========================================================

random.seed(SEED)

group_list = list(groups.values())

random.shuffle(group_list)

# Traiter les plus grands groupes en premier
group_list.sort(key=len, reverse=True)

result = {
    name: []
    for name in NAMES
}

counts = {
    name: Counter()
    for name in NAMES
}

target_sizes = {
    name: RATIOS[name] * len(paths)
    for name in NAMES
}

target_labels = {
    name: {
        label: RATIOS[name] * total[label]
        for label in LABELS
    }
    for name in NAMES
}

# ==========================================================
# 7. REPARTITION STRATIFIEE PAR GROUPES
# ==========================================================

print("Creation des splits...", flush=True)


def calculate_score(name, group_labels, group_size):

    current_size = len(result[name])
    new_size = current_size + group_size

    target_size = target_sizes[name]

    # Ecart par rapport au nombre d'images attendu
    size_error = (
        (new_size - target_size)
        / max(target_size, 1)
    ) ** 2

    # Ecart par rapport aux classes attendues
    class_error = 0

    for label in LABELS:

        new_count = (
            counts[name][label]
            + group_labels[label]
        )

        expected = target_labels[name][label]

        class_error += (
            (new_count - expected)
            / max(expected, 1)
        ) ** 2

    # Penaliser les splits deja trop remplis
    fill_ratio = current_size / max(target_size, 1)

    overflow = max(
        0,
        new_size - target_size
    ) / max(target_size, 1)

    return (
        10 * fill_ratio
        + 5 * size_error
        + 3 * class_error
        + 100 * overflow ** 2
    )


for group in group_list:

    group_labels = Counter(
        path.split("/")[3]
        for path in group
    )

    group_size = len(group)

    chosen = min(
        NAMES,
        key=lambda name: calculate_score(
            name,
            group_labels,
            group_size
        )
    )

    result[chosen].extend(group)

    counts[chosen].update(group_labels)

# ==========================================================
# 8. SAUVEGARDER LES SPLITS CANDIDATS
# ==========================================================

print("\n===== REPARTITION =====")

for name in NAMES:

    result[name].sort()

    output_file = OUTPUT / f"{name}.txt"

    output_file.write_text(
        "\n".join(result[name]) + "\n",
        encoding="utf-8"
    )

    print(
        name,
        len(result[name]),
        dict(counts[name])
    )

# ==========================================================
# 9. VERIFIER LES SPLITS
# ==========================================================

all_paths = []

for name in NAMES:
    all_paths.extend(result[name])

# Toutes les images sont conservees
assert len(all_paths) == len(paths)

# Aucune image dans plusieurs splits
assert len(all_paths) == len(set(all_paths))

# Toutes les images initiales sont presentes
assert set(all_paths) == set(paths)

# Aucun groupe pHash ne traverse plusieurs splits
membership = {
    path: name
    for name in NAMES
    for path in result[name]
}

for group in groups.values():

    assigned_splits = {
        membership[path]
        for path in group
    }

    assert len(assigned_splits) == 1

# Tous les splits doivent etre non vides
for name in NAMES:
    assert len(result[name]) > 0, (
        f"Erreur : {name} est vide !"
    )

# ==========================================================
# 10. CREER UN RAPPORT CSV
# ==========================================================

report_file = OUTPUT / "rapport_splits.csv"

with report_file.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "split",
        "total",
        "legitimate",
        "phishing",
        "pourcentage"
    ])

    for name in NAMES:

        writer.writerow([
            name,
            len(result[name]),
            counts[name]["legitimate"],
            counts[name]["phishing"],
            round(
                100 * len(result[name]) / len(paths),
                2
            )
        ])

# ==========================================================
# 11. RESULTAT FINAL
# ==========================================================

print("\n===== VERIFICATION =====")

print("Images conservees :", len(all_paths))
print("Doublons de chemins entre splits : 0")
print("Groupes pHash repartis entre splits : 0")

print("\nSPLITS CANDIDATS CREES")
print("Dossier :", OUTPUT)
print("Rapport :", report_file)

print("\nIMPORTANT :")
print("Aucune image supprimee automatiquement.")
print("Les pages de blocage restent a examiner.")
print("Ne pas encore remplacer contract/splits.")
