---
name: code-mode-guide
description: Reference examples for Chaos Code Mode (branch/adopt parallel testing and shell agent-tool fallback).
---
# Chaos Code Mode Guide

## Shell Fallback
Only when running scripts via `tools.run_command`: Python scripts can `from agent_tools import tools`, and `agent-tool --help` lists CLI wrappers. Prefer Python inside `create`/`branch` over shell wrappers.

## Parallel Test Pattern (`branch` -> `adopt`)
1. Save check & confirm failure:
```python
def check():
    """PASS when the text tests pass, else the end of the failure."""
    out = tools.run_command(command="python -m pytest tests/test_text.py -q")
    return "PASS" if "[exit code 0]" in out else out[-1500:]
```
2. Test competing hypotheses in parallel on isolated copies:
```python
regex = '''
tools.edit_file(path="app/text.py", old_text='return text.lower().replace(" ", "-")',
                new_text='return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")')
tools.edit_file(path="app/text.py", old_text="def slugify", new_text="import re\\n\\n\\ndef slugify")
'''
strip = '''
tools.edit_file(path="app/text.py", old_text='return text.lower().replace(" ", "-")',
                new_text='return text.lower().replace(" ", "-").strip("!,.")')
'''
return tools.branch({"regex": regex, "strip": strip}, check="print(tools.check())")
```
3. Apply winner & re-verify:
```python
tools.adopt("regex")
return tools.check()
```
