import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from data import FILES, RAW, SEEDS
from features import save_features

URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
ZIP = RAW / "oulad/oulad.zip"
DAYS = 35
SITE_TYPES = [
    "dataplus", "dualpane", "externalquiz", "forumng", "glossary", "homepage", "htmlactivity",
    "oucollaborate", "oucontent", "ouelluminate", "ouwiki", "page", "questionnaire", "quiz",
    "resource", "sharedsubpage", "subpage", "url",
]
KEY = ["code_module", "code_presentation", "id_student"]


def read_raw():
    with zipfile.ZipFile(ZIP) as file:
        info = pd.read_csv(file.open("studentInfo.csv"))
        sites = pd.read_csv(file.open("vle.csv"))
        clicks = pd.read_csv(file.open("studentVle.csv"))

    # node = số thứ tự dòng trong studentInfo.csv
    info["node"] = np.arange(len(info))

    # chỉ giữ 0 ≤ ngày học < 35
    clicks = clicks[clicks["date"].between(0, DAYS - 1)]

    # gắn node và loại học liệu cho từng dòng click
    clicks = clicks.merge(info[KEY + ["node"]], on=KEY)
    clicks["type"] = clicks["id_site"].map(sites.set_index("id_site")["activity_type"])
    return info, clicks


def count_features(num_nodes, clicks):
    node = clicks["node"].to_numpy()
    day = clicks["date"].to_numpy()
    site_type = clicks["type"].map({name: i for i, name in enumerate(SITE_TYPES)}).to_numpy()
    count = clicks["sum_click"].to_numpy()
    objects = clicks[["node", "id_site"]].drop_duplicates()

    # 55 cột = [35 ngày ‖ tổng click ‖ số học liệu khác nhau ‖ 18 loại học liệu]
    counts = np.zeros((num_nodes, DAYS + 2 + len(SITE_TYPES)), dtype=np.int64)

    # cột 0–34: số click mỗi ngày
    np.add.at(counts, (node, day), count)

    # cột 35: tổng số click
    np.add.at(counts, (node, DAYS), count)

    # cột 36: số học liệu khác nhau
    np.add.at(counts, (objects["node"].to_numpy(), DAYS + 1), 1)

    # cột 37–54: số click của mỗi loại học liệu
    np.add.at(counts, (node, DAYS + 2 + site_type), count)
    return counts


if __name__ == "__main__":
    paths = [Path(str(FILES["oulad"]).format(seed=seed)) for seed in SEEDS]
    if all(path.exists() for path in paths):
        print("Dữ liệu đã có sẵn trong", paths[0].parent)
    else:
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        if not ZIP.exists():
            print("Đang tải", ZIP.name, flush=True)
            urllib.request.urlretrieve(URL, ZIP)
        info, clicks = read_raw()
        counts = count_features(len(info), clicks)

        # y = 1 nếu kết quả là Withdrawn
        y = (info["final_result"] == "Withdrawn").to_numpy(dtype=np.int64)
        course_id = (info["code_module"] + "_" + info["code_presentation"]).to_numpy(dtype=str)
        save_features("oulad", counts, info["node"].to_numpy(), info["id_student"].to_numpy(), course_id, y)
