"""兼容历史工作进程入口；实际实现在 answer 目录。"""
if __name__ == "__main__":
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).parent / "answer" / "dynamic_worker.py"), run_name="__main__")
else:
    import sys
    from flowagent.core.answer import dynamic_worker as _module
    sys.modules[__name__] = _module
