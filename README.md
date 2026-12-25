# WWQuokkaSims (working with Quokka simulations)

`ww_quokka_sims` reads [Quokka](https://github.com/quokka-astro/quokka) snapshots into [jormi](https://github.com/AstroKriel/PythonHelpers) field types, either at their native AMR resolution or on the uniform base grid. On top of the stored fields, it derives a growing set of others, such as energies, vorticity, helicities and Helmholtz decompositions, and it sets up test problems. It also comes with command line tools that make slices, spectra, PDFs and time series from a run. Pass `-h` to any script for usage details.

## Getting set up

```bash
git clone git@github.com:AstroKriel/WWQuokkaSims.git
cd WWQuokkaSims
uv sync
```

## Loading a slab of a snapshot

When a calculation splits the domain over processes, each process can load only its own planes along the first axis:

```python
from ww_quokka_sims.sim_io.snapshots import load_snapshot

with load_snapshot.QuokkaSnapshot(snapshot_dir="<path/to/plt>") as snapshot:
    flow_slab = snapshot.load_flow_slab(
        planes=slice(0, 64),
        gamma=5.0 / 3.0,
    )
```

`flow_slab` holds the density, velocity, magnetic field and pressure as plain arrays: `rho_sarray_3d`, `v_varray_3d`, `b_varray_3d` and `p_sarray_3d`. Pass `gamma=None` to leave out the pressure, and `dtype=numpy.float32` to halve the memory. Only the boxes that touch the slab are read, one at a time.

> **Note:** only the base level is read, so a refined snapshot is seen at its base resolution.

> **Note:** a box that crosses the edge of a slab is read whole by both processes, so reading is fastest when the slabs are at least as thick as the boxes.

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
