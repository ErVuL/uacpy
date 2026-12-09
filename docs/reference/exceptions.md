# Errors and warnings

The errors uacpy raises and the warning categories it emits: catch a refusal
by its `code`, filter a warning by its cause.

## Example

```python
import warnings
import uacpy

try:
    uacpy.Receiver(depths=[-5.0], ranges=[1000.0])
except uacpy.ConfigurationError as exc:
    print(exc.code)                     # value.negative

ssp = uacpy.SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1490.0)])
with warnings.catch_warnings():
    warnings.simplefilter('ignore', category=uacpy.FallbackWarning)
    print(ssp.sound_speed_at([150.0]))  # held at the deepest value, silently
```

## Gotchas

- **`DataFetchError` or `ConfigurationError` depends on who can act.** A
  source that cannot give a value at the place asked (a service down, no
  coverage, a masked cell, an unreadable cached file) raises
  `DataFetchError`: try another source or pass the value. A dataset not
  installed in the cache, or a source asked for without an argument it
  needs (`date=`), is a `ConfigurationError`: the call or the install has
  to change. The data guide's "Live sources fail; that is normal" says why.
- **A binary killed by `SIGKILL` leaves no diagnostics.** On Linux the usual
  sender is the out-of-memory killer (`dmesg` confirms it): a coarser grid,
  fewer frequencies or more memory.
- **A timed-out run did not fail.** `ModelExecutionError` with
  `timed_out=True` means the run outgrew the engine's `timeout` knob: raise
  it (`None` for no limit) or make the run smaller.

```{api-page}
```
