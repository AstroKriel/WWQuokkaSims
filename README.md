# Working With Quokka Sims

`ww_quokka_sims` loads [Quokka](https://github.com/quokka-astro/quokka) snapshots into [jormi](https://github.com/AstroKriel/PythonHelpers) field types, derives the common MHD quantities, and sets up standard MHD test problems. It also installs command line tools for common diagnostics, such as slices, spectra, PDFs and time series; run any of them with `-h` for usage.

## Getting set up

```bash
git clone git@github.com:AstroKriel/WWQuokkaSims.git ww-quokka-sims
cd ww-quokka-sims
uv sync
```

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
