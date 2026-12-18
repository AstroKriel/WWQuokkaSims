# Working With Quokka Simulations

`ww_quokka_sims` reads [Quokka](https://github.com/quokka-astro/quokka) snapshots into [jormi](https://github.com/AstroKriel/PythonHelpers) field types, either at their native AMR resolution or on the uniform base grid. On top of the stored fields, it derives a growing set of others, such as energies, vorticity, helicities and Helmholtz decompositions, and it sets up test problems. It also comes with command line tools that make slices, spectra, PDFs and time series from a run. Pass `-h` to any script for usage details.

## Getting set up

```bash
git clone git@github.com:AstroKriel/WWQuokkaSims.git ww-quokka-sims
cd ww-quokka-sims
uv sync
```

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
