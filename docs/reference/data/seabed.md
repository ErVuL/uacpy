# Seabed

Seabed records from samples, maps and models, the grain-size relations from
ϕ to geoacoustics, and a bottom from your own samples. `fetch_bottom` is on
the [ocean data](index.md) page.

## API

```{api-page}
```

## Example

The conversions need no data; the fetchers read the cache
(`./install.sh --data sediment`, …) or the network.

```python
import uacpy

geo = uacpy.data.grain_size_to_geoacoustics(2.0)        # medium sand
print({name: round(value, 3) for name, value in geo.items()})
print(round(uacpy.data.grain_size_from_density(1.9), 3))
print(uacpy.data.pelagic_lithology(4800.0, 0.0, -140.0))

bottom = uacpy.data.bottom_from_samples(
    lats=[45.00, 45.01, 45.00], lons=[-6.00, -5.60, -5.10],
    phis=[1.5, 3.0, 7.5], start=(45.0, -6.0), end=(45.0, -5.0),
    n_points=5, max_distance_km=25.0)
print([column.halfspace.grain_size_phi for column in bottom.columns])
```

```text
record = uacpy.data.fetch_sediment_sample((45.6, -6.2))
column = uacpy.data.fetch_crust1_profile((45.6, -6.2))
```

## Pitfalls

- **`model` picks bulk or near-surface values.** `'hamilton'` gives
  measured bulk properties. Above 1 ϕ, `'apl-uw'` gives the lower speed and
  density APL-UW fitted to acoustic data, an average over the top
  centimetres. Take `'apl-uw'` above 10 kHz, and `'hamilton'` where sound
  reaches metres into the seabed or a study needs measured properties.
- **The default fit is the continental terrace's.** Hamilton & Bachman's
  fits are named for where their samples came from, so only the caller
  knows the site. A deep-ocean site wants an abyssal fit:
  `hamilton_fit='abyssal-hill'` or `'abyssal-plain'`.
