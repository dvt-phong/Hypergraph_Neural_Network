# Raw XuetangX files read by the authors' own pipelines (VARIANT=orig of run_cfin.sh, run_catfhn.sh,
# run_mstgcn.sh); sourced by them after ROOT is set. prepare_orig_raw:
#   - extracts prediction_data.tar.gz (from src/1_download.py) to data/raw/xuetangx/prediction_log/
#     (train_log.csv, test_log.csv, train_truth.csv, test_truth.csv; about 6 GB), once;
#   - downloads user_info.csv (age, gender, education of every user) next to course_info.csv, once.
RAW_DIR="$ROOT/data/raw/xuetangx"
USER_INFO_URL="https://lfs.aminer.cn/misc/moocdata/data/user_info.csv"

prepare_orig_raw() {
    [ -f "$RAW_DIR/prediction_data.tar.gz" ] && [ -f "$RAW_DIR/course_info.csv" ] \
        || { echo "Missing $RAW_DIR/prediction_data.tar.gz or course_info.csv; run src/1_download.py first"; exit 1; }
    if [ ! -f "$RAW_DIR/prediction_log/.extracted" ]; then
        echo "Extracting prediction_data.tar.gz to $RAW_DIR/prediction_log/ ..."
        tar -xzf "$RAW_DIR/prediction_data.tar.gz" -C "$RAW_DIR"
        for f in train_log.csv test_log.csv train_truth.csv test_truth.csv; do
            [ -f "$RAW_DIR/prediction_log/$f" ] || { echo "prediction_log/$f missing after extraction"; exit 1; }
        done
        touch "$RAW_DIR/prediction_log/.extracted"
    fi
    if [ ! -f "$RAW_DIR/user_info.csv" ]; then
        echo "Downloading user_info.csv ..."
        curl -fL -o "$RAW_DIR/user_info.csv.part" "$USER_INFO_URL" || wget -O "$RAW_DIR/user_info.csv.part" "$USER_INFO_URL"
        mv "$RAW_DIR/user_info.csv.part" "$RAW_DIR/user_info.csv"
    fi
}
