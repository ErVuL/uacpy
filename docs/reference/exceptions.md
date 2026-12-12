# Errors and warnings

The errors uacpy raises and the warning categories it emits: catch a refusal
by its `code`, filter a warning by its cause.

## API

```{api-page}
```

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
