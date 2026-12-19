"""Immutable Hub sources for the SFT comparison and its held-out benchmarks."""

from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from nanochat.paths import get_datasets_dir
from tasks.common import HubDataset


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str

    def load(self, *files: str) -> HubDataset:
        # The Hub's generated Parquet listing can change independently of a release.
        # Download the published files by commit and concatenate in physical row order.
        paths = [
            hf_hub_download(
                repo_id=self.repo, repo_type="dataset", revision=self.revision,
                filename=name, cache_dir=get_datasets_dir() / "task_data" / "hub", token=False,
            )
            for name in files
        ]
        return HubDataset(pa.concat_tables([pq.read_table(path) for path in paths]))


SMOLTALK_PLUS = Release("mapleL/SmolTalkSmallPlus", "d8eb275370fa7a198af7b74b351141a0a8bfd104")
GSM8K_PLUS = Release("mapleL/GSM8KPlusPlus", "87f1d5415c28fe907aad9738d60cdb4c581b386a")
HUMANEVAL_PLUS = Release("mapleL/HumanEvalPlusPlus", "424f6623b534313b842290c2db6b967d078368fa")
MMLU_RELEASE = Release("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe")
