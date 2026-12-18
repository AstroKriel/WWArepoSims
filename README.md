# Working With AREPO Sims

`ww_arepo_sims` loads [AREPO](https://arepo-code.org/) snapshots and their halo catalogues through [paicos](https://github.com/tberlok/paicos), derives the common thermal and MHD quantities, and makes slices through a chosen galaxy. Run `arepo-plot-galaxy-slices -h` for the command line tool.

## Getting set up

`ww_arepo_sims` installs [jormi](https://github.com/AstroKriel/PythonHelpers) from the folder next to it, so it is meant to be used as a submodule within [Asgard](https://github.com/AstroKriel/Asgard).

```bash
cd Asgard/sindri/submodules/ww-arepo-sims
uv sync
```

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
