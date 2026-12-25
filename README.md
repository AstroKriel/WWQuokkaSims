# WWQuokkaSims (working with Quokka simulations)

`ww_quokka_sims` reads [Quokka](https://github.com/quokka-astro/quokka) snapshots into [jormi](https://github.com/AstroKriel/PythonHelpers) field types, either at their native AMR resolution or on the uniform base grid. On top of the stored fields, it derives a growing set of others, such as energies, vorticity, helicities and Helmholtz decompositions, and it sets up test problems. It also comes with command line tools that make slices, spectra, PDFs and time series from a run. Pass `-h` to any script for usage details.

## Getting set up

```bash
git clone git@github.com:AstroKriel/WWQuokkaSims.git
cd WWQuokkaSims
uv sync
```

## Loading part of a snapshot

A snapshot can be too large for one process, or only a region of it may be needed. `load_subdomain_fields` loads the density, velocity, magnetic field and pressure over a `jormi` `Subdomain_3D`, such as the planes that one process of an MPI calculation holds:

```python
from jormi.ww_fields.uniform_grid.fields_3d import domain_models
from ww_quokka_sims.sim_io.snapshots import load_snapshot

with load_snapshot.QuokkaSnapshot(snapshot_dir="<path/to/plt>") as snapshot:
    full_domain = snapshot.load_3d_uniform_grid_domain()
    subdomain_fields = snapshot.load_subdomain_fields(
        subdomain_3d=domain_models.Subdomain_3D(
            full_domain=full_domain,
            cell_range=(slice(0, 64), slice(0, full_domain.resolution[1]), slice(0, full_domain.resolution[2])),
        ),
        gamma=5.0 / 3.0,
    )
```

The result holds `density_sfield_3d`, `velocity_vfield_3d`, `magnetic_vfield_3d` and `pressure_sfield_3d`. Pass `gamma=None` to leave out the pressure, and `dtype=numpy.float32` to halve the memory. Only the boxes that touch the subdomain are read, one at a time.

> **Note:** only the base level is read, so a refined snapshot is seen at its base resolution.

> **Note:** a box that crosses the edge between two processes is read whole by both, so reading is fastest when the subdomains are at least as thick as the boxes.

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
