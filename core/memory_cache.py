"""プロセス内の期限付きキャッシュ（レビュー取得結果の保持用）.

st.cache_data の関数の中からは画面を逐次更新できず、外からキャッシュの有無も調べられない。
そのため、取得結果のキャッシュをこのクラスで明示的に持ち、
「キャッシュにあれば即座に返す / なければ進捗を表示しながら取得する」を呼び出し側で分けられるようにする。
UI（Streamlit等）には依存しない。永続キャッシュ（ロードマップ4）を入れるときは、この層の裏に置く。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Callable, Dict, Generic, Hashable, Optional, Tuple, TypeVar

V = TypeVar("V")


class TTLCache(Generic[V]):
    """スレッドから使っても安全な、有効期限と件数上限つきのキャッシュ.

    - 有効期限（ttl_sec）を過ぎた値は無いものとして扱う
    - 件数が上限（max_entries）を超えたら、最も長く使われていないものから捨てる
    - get_or_compute() は、同じキーの計算が同時に走らないようキーごとにロックする
      （比較ページの並列取得で、同じゲームを二重に取得しないため）
    """

    def __init__(
        self, ttl_sec: float = 3600.0, max_entries: int = 20, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = float(ttl_sec)
        self._max = int(max_entries)
        self._clock = clock
        self._data: "OrderedDict[Hashable, Tuple[float, V]]" = OrderedDict()
        self._lock = threading.Lock()
        self._key_locks: Dict[Hashable, threading.Lock] = {}

    def _expired(self, stored_at: float) -> bool:
        return self._clock() - stored_at > self._ttl

    def get(self, key: Hashable) -> Optional[V]:
        """有効な値があれば返す（なければ None）."""
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            stored_at, value = item
            if self._expired(stored_at):
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def __contains__(self, key: Hashable) -> bool:
        return self.get(key) is not None

    def put(self, key: Hashable, value: V) -> None:
        """値を保存する。上限を超えたら最も長く使われていないものを捨てる."""
        with self._lock:
            self._data[key] = (self._clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def get_or_compute(self, key: Hashable, compute: Callable[[], V]) -> V:
        """キャッシュにあれば返し、なければ compute() の結果を保存して返す.

        compute() が例外を出したときは保存しない（失敗はキャッシュしない）。
        """
        value = self.get(key)
        if value is not None:
            return value
        with self._lock:
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            value = self.get(key)          # 待っている間に別スレッドが取得したかもしれない
            if value is not None:
                return value
            value = compute()
            self.put(key, value)
            return value

    def clear(self) -> None:
        """すべて捨てる."""
        with self._lock:
            self._data.clear()
            self._key_locks.clear()

    def __len__(self) -> int:
        with self._lock:
            return sum(1 for stored_at, _ in self._data.values() if not self._expired(stored_at))
