# WWQuokkaSims (working with Quokka simulations)

`ww_quokka_sims` reads [Quokka](https://github.com/quokka-astro/quokka) snapshots into [jormi](https://github.com/AstroKriel/PythonHelpers) field types, either at their native AMR resolution or on the uniform base grid. On top of the stored fields, it derives a growing set of others, such as energies, vorticity, helicities and Helmholtz decompositions, and it sets up test problems. It also comes with command line tools that make slices, spectra, PDFs and time series from a run. Pass `-h` to any script for usage details.

## Getting set up

```bash
git clone git@github.com:AstroKriel/WWQuokkaSims.git
cd WWQuokkaSims
uv sync
```

## Setting up a simulation

`quokka-setup-sim` saves the `sim_params.toml` of a problem in its own directory, ready for Quokka to run:

```bash
uv run quokka-setup-sim \
    --problem current_sheet \
    --sim-dir <path/to/sim> \
    --compute-scheme q26 \
    --averaging-scheme b25 \
    --reconstruction-order ppm_ep \
    --num-cells 512 512 8
```

Each problem has its own options. `quokka-setup-sim -h` lists the problems, and `quokka-setup-sim --problem <problem> -h` shows what one needs, with the default of everything else.

The command only passes its options on to `build_sim_params` of that problem, in `sim_setup/problem_setups/`. A script that sets up many simulations can call the same function:

```python
from ww_quokka_sims.sim_setup import problem_setups

sim_params = problem_setups.current_sheet.build_sim_params(
    compute_scheme_key="q26",
    averaging_scheme_key="b25",
    reconstruction_order_key="ppm_ep",
    num_cells=(512, 512, 8),
)
sim_params.save_to_file(output_path="<path/to/sim>/sim_params.toml")
```

A problem or parameter added there shows up in the command by itself.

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
    )
```

The result holds `density_sfield_3d`, `velocity_vfield_3d`, `magnetic_vfield_3d` and `pressure_sfield_3d`. Pass `include_pressure=False` to skip the pressure, and `dtype=numpy.float32` to halve the memory. Only the boxes that touch the subdomain are read, one at a time.

> **Note:** only the base level is read, so a refined snapshot is seen at its base resolution.

> **Note:** a box that crosses the edge between two processes is read whole by both, so reading is fastest when the subdomains are at least as thick as the boxes.

### Pressure and plasma beta

The pressure depends on the equation of state that the simulation was run with, which is never assumed. It comes from the first of these that is there:

1. `gas_pressure`, which Quokka stores if it is listed in `derived_vars` of the param TOML file.
2. The `eos` block of the snapshot's `metadata.yaml`, which Quokka stores since [quokka#2443](https://github.com/quokka-astro/quokka/pull/2443) (December 2026). An isothermal gas uses `density * cs_isothermal^2`.

Without either, it stops with an error. The equation of state is only ever read from the snapshot, so for a snapshot that does not store one, add the values that the simulation was run with to its `metadata.yaml`. Every snapshot has its own file, so for a whole run:

```bash
for snapshot_dir in <path/to/run>/plt*/; do
    echo 'eos: {backend: ideal, gamma: 1.4}' >> "${snapshot_dir}metadata.yaml"
done
```

For an isothermal gas, add `eos: {backend: ideal, gamma: 1, cs_isothermal: <sound speed>}` instead.

Every saved result that depends on the pressure records what it was computed from, as `pressure_source`: `gas_pressure`, or the stored value, such as `gamma=1.4`. A saved result is only reused if this matches the snapshot, so correcting `metadata.yaml` makes the tools compute it again.

> **Note:** after a restart, Quokka can store the equation of state of the build that wrote the checkpoint ([quokka#2517](https://github.com/quokka-astro/quokka/issues/2517)). This only matters if it was changed between the two builds; `gas_pressure` is not affected. If so, correct `metadata.yaml`.

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
