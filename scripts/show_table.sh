set -euo pipefail
#параметры по умолчанию
TABLE_FORM=${TABLE_FORM:-Experiment|Created|mae|mse|r2|model.n_estimators|model.max_depth|model.learning_rate}
#разбор аргументов
while [[ $# -gt 0 ]]; do
  case "$1" in
    -f|--table-form)  TABLE_FORM="$2"; shift 2 ;;
    *) echo "неизвестный аргумент: $1" >&2; usage >&2; exit 2 ;;
  esac
done

dvc exp show --no-pager --drop '.*' --keep "$TABLE_FORM"
