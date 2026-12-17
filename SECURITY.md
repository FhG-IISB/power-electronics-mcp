# Security Policy

## Supported versions

This project follows a single-track release model - only the latest tagged release on
PyPI receives security fixes. The `main` branch is the development line; security
patches land there and ship in the next release.

| Version             | Supported          |
|---------------------|--------------------|
| Latest `main`       | :white_check_mark: |
| Latest PyPI release | :white_check_mark: |
| All older releases  | :x:                |

## Reporting a vulnerability

If you believe you have found a security vulnerability, **please do not file a public
issue**. Public disclosure before a fix is available puts other users at risk.

Report privately by one of:

- Email the project maintainer (TODO: set the contact address here and in
  `pyproject.toml`'s `authors`) with `[power-electronics-mcp security]` in the subject line.
- GitHub's private vulnerability reporting on this repository (Security →
  Report a vulnerability).

Please include:

1. A description of the vulnerability and what it allows.
2. The shortest reproduction you have.
3. The version (`python -c "import power_electronics_mcp; print(power_electronics_mcp.__version__)"`)
   and environment details.
4. Whether you would like to be credited, and how.

## Scope

Security-relevant surface of this project:

- The MCP server runs the tool code locally with no sandbox by default; a malicious or
  untrusted knowledge base (`data/`) or a malicious tool argument could trigger
  arbitrary computation. `PE_DESIGN_MCP_MEM_LIMIT` and the optional bwrap sandbox
  (`PE_DESIGN_MCP_SANDBOX`) are the hardening knobs.
- External solvers (elmer, ngspice, kicad-cli, fasthenry/fastcap binaries) are invoked
  via subprocess with argument sanitisation; a tampered binary is out of scope.
- Parsing untrusted files (datasheet PDFs, SVG curves, KiCad boards).

Out of scope by default: bugs that require already-running arbitrary code in the same
Python process, and denial of service through excessive compute in user-supplied input.
