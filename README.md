# CMR-MULTI Challenge (MICCAI 2026)

https://mwm2026.github.io/cmr-multi

## Setup instructions

```bash
# install uv (per user)
curl -LsSf https://astral.sh/uv/install.sh | sh
# install datalad (per user)
uv tool install datalad
# setup git (if not already done)
git config --global user.email "your.mail@uni-wuerzburg.de"
git config --global user.name "Your Name"
# download project repo
datalad clone http://132.187.198.63:3000/iimog/cmr-multi
# get the actual data
cd cmr-multi
datalad get data
```
