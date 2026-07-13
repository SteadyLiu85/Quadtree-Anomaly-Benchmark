from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class SampleRecord:
    image_path: Path
    label_name: str
    label_id: int
    split: str = ""
    category: str = ""
    defect_type: str = ""
    mask_path: Optional[Path] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def is_normal(self) -> bool:
        return self.label_id == 0


@dataclass
class DatasetIndex:
    records: List[SampleRecord]
    source_type: str
    root: Path

    def filter(
        self,
        *,
        category: Optional[str] = None,
        split: Optional[str] = None,
        label_mode: Optional[str] = None,
    ) -> "DatasetIndex":
        records = self.records
        if category:
            records = [record for record in records if record.category == category]
        if split:
            records = [record for record in records if record.split == split]
        if label_mode == "normal_only":
            records = [record for record in records if record.is_normal]
        elif label_mode == "anomaly_only":
            records = [record for record in records if not record.is_normal]
        return DatasetIndex(records=records, source_type=self.source_type, root=self.root)

    def summary(self) -> Dict:
        per_category = {}
        for record in self.records:
            key = record.category or "<uncategorized>"
            bucket = per_category.setdefault(key, {"total": 0, "normal": 0, "anomaly": 0, "splits": {}})
            bucket["total"] += 1
            bucket["normal"] += int(record.is_normal)
            bucket["anomaly"] += int(not record.is_normal)
            split_name = record.split or "<none>"
            bucket["splits"][split_name] = bucket["splits"].get(split_name, 0) + 1
        return {
            "source_type": self.source_type,
            "root": str(self.root),
            "total_records": len(self.records),
            "categories": per_category,
        }
