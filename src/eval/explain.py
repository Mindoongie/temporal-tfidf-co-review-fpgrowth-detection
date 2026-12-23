"""Tên và cách in các yếu tố của mô hình M2, dùng chung cho gói tra cứu và trang thử viết review."""
from __future__ import annotations

import re

from src.behavior.behavior_features import FEATURES as BEHAVIOR
from src.text.near_duplicates import FEATURES as DUPLICATES
from src.text.text_features import STYLE

# Mô tả gốc của cột gần trùng viết tắt "như trên", đứng một mình thì không đọc được
NAMED = {**BEHAVIOR, **STYLE, **DUPLICATES, "txt_dup_max_sim": "Độ giống cao nhất với một review đã có",
         "txt_dup_max_sim_same_user": "Độ giống cao nhất với review khác của chính user",
         "txt_dup_max_sim_other_user": "Độ giống cao nhất với review của user khác"}
CONTENT = "Nội dung bài viết (100 chiều SVD của TF-IDF)"


def value_kind(col: str) -> str:
    """Cách in giá trị: có/không, phần trăm, thứ trong tuần, số."""
    return "flag" if "_is_" in col else "weekday" if "day_of_week" in col else "percent" if re.search("ratio|pct|max_sim", col) else "number"
