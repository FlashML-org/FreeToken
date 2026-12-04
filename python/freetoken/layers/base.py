from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, Generic, Iterator, List, TypeAlias, TypeVar

import torch

_STATE_DICT: TypeAlias = Dict[str, torch.Tensor]


def _concat_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class BaseOP:
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def register_shard(self, name: str, spec: Any, *, group: Any) -> None:
        """Declare how tensor attribute ``name`` is sliced across ``group`` at load time."""
        if not isinstance(self.__dict__.get(name), torch.Tensor):
            raise ValueError(f"{type(self).__name__}.{name} is not a tensor attribute")
        from freetoken.distributed.plan import ShardEntry

        specs = self.__dict__.get("_shard_specs")
        if specs is None:
            specs = {}
            self._shard_specs = specs
        specs[name] = ShardEntry(spec=spec, group=group)

    def shard_specs(self, *, prefix: str = "", result: Dict[str, Any] | None = None) -> Dict[str, Any]:
        result = result if result is not None else {}
        local_specs = self.__dict__.get("_shard_specs")
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            key = _concat_prefix(prefix, name)
            if isinstance(param, torch.Tensor):
                if local_specs is not None and name in local_specs:
                    result[key] = local_specs[name]
            elif isinstance(param, BaseOP):
                param.shard_specs(prefix=key, result=result)
        return result

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        result = result if result is not None else {}

        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                result[_concat_prefix(prefix, name)] = param
            elif isinstance(param, BaseOP):
                param.state_dict(prefix=_concat_prefix(prefix, name), result=result)

        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                item = state_dict.pop(_concat_prefix(prefix, name))
                assert isinstance(item, torch.Tensor)
                assert param.shape == item.shape and param.dtype == item.dtype
                setattr(self, name, item)
            elif isinstance(param, BaseOP):
                param.load_state_dict(
                    state_dict, prefix=_concat_prefix(prefix, name), _internal=True
                )

        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")


class StateLessOP(BaseOP):
    def __init__(self):
        super().__init__()

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        return result if result is not None else {}

    def shard_specs(self, *, prefix: str = "", result: Dict[str, Any] | None = None) -> Dict[str, Any]:
        return result if result is not None else {}


T = TypeVar("T", bound=BaseOP)


class OPList(BaseOP, Generic[T]):
    def __init__(self, ops: List[T]):
        super().__init__()
        self.op_list = ops

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        result = result if result is not None else {}
        for i, op in enumerate(self.op_list):
            op.state_dict(prefix=_concat_prefix(prefix, str(i)), result=result)
        return result

    def shard_specs(self, *, prefix: str = "", result: Dict[str, Any] | None = None) -> Dict[str, Any]:
        result = result if result is not None else {}
        for i, op in enumerate(self.op_list):
            op.shard_specs(prefix=_concat_prefix(prefix, str(i)), result=result)
        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for i, op in enumerate(self.op_list):
            op.load_state_dict(state_dict, prefix=_concat_prefix(prefix, str(i)), _internal=True)

        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")


def iter_ops(root: BaseOP) -> Iterator[BaseOP]:
    """Each op under ``root`` once, ``root`` first; an op's attributes are read after it is yielded."""
    seen: set[int] = set()

    def walk(op: BaseOP) -> Iterator[BaseOP]:
        if id(op) in seen:
            return
        seen.add(id(op))
        yield op
        for value in vars(op).values():
            if isinstance(value, BaseOP):
                yield from walk(value)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, BaseOP):
                        yield from walk(item)

    return walk(root)
