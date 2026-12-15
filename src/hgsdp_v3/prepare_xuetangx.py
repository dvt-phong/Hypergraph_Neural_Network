import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from data import FILES, RAW, SEEDS
from features import save_features

URL = "https://lfs.aminer.cn/misc/moocdata/data/"
FOLDER = RAW / "xuetangx"
DAYS = 35
ACTIONS = [
    "seek_video", "play_video", "pause_video", "stop_video", "load_video",
    "problem_get", "problem_check", "problem_save", "reset_problem", "problem_check_correct", "problem_check_incorrect",
    "create_thread", "create_comment", "delete_thread", "delete_comment", "close_forum",
    "click_info", "click_courseware", "click_about", "click_forum", "click_progress", "close_courseware",
]
NO_OBJECT = ["", "na", "n/a", "none", "null", "no data", "-"]
LOG_COLUMNS = ["enroll_id", "username", "course_id", "action", "object", "time"]


def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in ["prediction_data.tar.gz", "course_info.csv"]:
        if not (FOLDER / name).exists():
            print("Đang tải", name, flush=True)
            urllib.request.urlretrieve(URL + name, FOLDER / name)


def read_raw():
    courses = pd.read_csv(FOLDER / "course_info.csv").drop_duplicates("course_id", keep="last")
    start = pd.to_datetime(courses.set_index("course_id")["start"].str[:10])

    labels, enrollments, events, objects = [], [], [], []
    with tarfile.open(FOLDER / "prediction_data.tar.gz", "r|gz") as tar:
        for member in tar:
            name = Path(member.name).name

            if name in ["train_truth.csv", "test_truth.csv"]:
                labels.append(pd.read_csv(tar.extractfile(member)))

            if name in ["train_log.csv", "test_log.csv"]:
                for log in pd.read_csv(tar.extractfile(member), usecols=LOG_COLUMNS, dtype=str,
                                       keep_default_na=False, chunksize=2_000_000):
                    log["enroll_id"] = log["enroll_id"].astype(int)
                    enrollments.append(log.drop_duplicates("enroll_id")[["enroll_id", "username", "course_id"]])

                    # ngày học = ngày của sự kiện − ngày mở khóa học
                    log["day"] = (pd.to_datetime(log["time"].str[:10]) - log["course_id"].map(start)).dt.days

                    # chỉ giữ 22 hành động và 0 ≤ ngày học < 35
                    log = log[log["action"].isin(ACTIONS) & log["day"].between(0, DAYS - 1)]

                    # số sự kiện của từng (lượt đăng ký, ngày, hành động)
                    events.append(log.groupby(["enroll_id", "day", "action"]).size().reset_index(name="count"))

                    # các cặp (lượt đăng ký, học liệu) khác nhau
                    log["object"] = log["object"].str.strip()
                    log = log[~log["object"].str.lower().isin(NO_OBJECT)]
                    objects.append(log[["enroll_id", "object"]].drop_duplicates())
                print("Đã đọc xong", name, flush=True)

    labels = pd.concat(labels).sort_values("enroll_id")
    enrollments = pd.concat(enrollments).drop_duplicates("enroll_id").set_index("enroll_id")
    return labels, enrollments, pd.concat(events), pd.concat(objects).drop_duplicates()


def count_features(enroll_id, events, objects):
    # node = thứ hạng của enroll_id
    node_of = pd.Series(np.arange(len(enroll_id)), index=enroll_id)
    events = events[events["enroll_id"].isin(enroll_id)]
    objects = objects[objects["enroll_id"].isin(enroll_id)]
    node = node_of[events["enroll_id"]].to_numpy()
    day = events["day"].to_numpy(dtype=int)
    action = events["action"].map({name: i for i, name in enumerate(ACTIONS)}).to_numpy()
    count = events["count"].to_numpy()

    # 59 cột = [35 ngày ‖ tổng sự kiện ‖ số học liệu khác nhau ‖ 22 hành động]
    counts = np.zeros((len(enroll_id), DAYS + 2 + len(ACTIONS)), dtype=np.int64)

    # cột 0–34: số sự kiện mỗi ngày
    np.add.at(counts, (node, day), count)

    # cột 35: tổng số sự kiện
    np.add.at(counts, (node, DAYS), count)

    # cột 36: số học liệu khác nhau
    np.add.at(counts, (node_of[objects["enroll_id"]].to_numpy(), DAYS + 1), 1)

    # cột 37–58: số sự kiện của mỗi hành động
    np.add.at(counts, (node, DAYS + 2 + action), count)
    return counts


if __name__ == "__main__":
    paths = [Path(str(FILES["xuetangx"]).format(seed=seed)) for seed in SEEDS]
    if all(path.exists() for path in paths):
        print("Dữ liệu đã có sẵn trong", paths[0].parent)
    else:
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        download()
        labels, enrollments, events, objects = read_raw()
        enroll_id = labels["enroll_id"].to_numpy()
        counts = count_features(enroll_id, events, objects)
        info = enrollments.loc[enroll_id]
        save_features("xuetangx", counts, enroll_id, info["username"].to_numpy(dtype=np.int64),
                      info["course_id"].to_numpy(dtype=str), labels["truth"].to_numpy())
