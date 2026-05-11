"""S3 storage backend. boto3 is imported lazily."""

from __future__ import annotations

from typing import Iterable, Optional

from resagent.storage.base import Storage


class S3Storage(Storage):
    def __init__(self, bucket: str, prefix: str = "resagent/", region: Optional[str] = None):
        try:
            import boto3  # type: ignore
        except ImportError as e:
            raise RuntimeError("boto3 not installed. `pip install resagent[s3]`") from e
        self.bucket = bucket
        self.prefix = prefix.rstrip("/") + "/"
        self._s3 = boto3.client("s3", region_name=region)

    def _full(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def put_bytes(self, key: str, data: bytes) -> str:
        self._s3.put_object(Bucket=self.bucket, Key=self._full(key), Body=data)
        return self.uri(key)

    def get_bytes(self, key: str) -> bytes:
        obj = self._s3.get_object(Bucket=self.bucket, Key=self._full(key))
        return obj["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self.bucket, Key=self._full(key))
            return True
        except Exception:
            return False

    def list_prefix(self, prefix: str) -> Iterable[str]:
        paginator = self._s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self._full(prefix)):
            for obj in page.get("Contents", []) or []:
                yield obj["Key"][len(self.prefix):]

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=self._full(key))

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{self._full(key)}"
