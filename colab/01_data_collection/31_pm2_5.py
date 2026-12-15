import base64 as _pmb64
import datetime as _pmdt
import gzip as _pmgz
import io as _pmio
import time as _pmtime
import numpy as _pmnp
import pandas as _pmpd
import requests as _pmreq

PM_START, PM_END = "2015-01-01", "2025-12-31"
PM_UA = "ads-survey-colab/1.0 (personal research notebook; python-requests)"
PM_PCD_BASE = "https://pcd.gdcatalog.go.th/dataset/78495048-ce78-4b53-b6b9-63610fc9e841/resource/"
PM_PCD_FILES = {
    2015: "ab49f737-e0b3-4a38-9353-c665f22f3d8a/download/aqpm2.5bangkokmetropolitanregion2558.csv",
    2016: "b2f28cbc-39f6-4109-987c-32c8deb7f2b5/download/aqpm2.5bangkokmetropolitanregion2559.csv",
    2017: "86f496d1-c1d7-414e-a3ab-77012ead0609/download/aqpm2.5bangkokmetropolitanregion2560.csv",
    2018: "f90c1537-8945-4550-a03e-d9707ad204c5/download/aqpm2.5bangkokmetropolitanregion2561.csv",
    2019: "34bf6524-f421-4f19-b771-9ea6f2c09155/download/aqpm2.5bangkokmetropolitanregion2562.csv",
    2020: "891ffa28-4fbb-460f-98f5-fbe53f4f6878/download/aqpm2.5bangkokmetropolitanregion2563.csv",
    2021: "db3b9fb8-9942-41e5-b2de-bc8921b77ecb/download/pm2.52021.csv",
    2022: "abef7c27-0493-4926-a751-549a19d55159/download/pm2.52022.csv",
    2023: "c0953258-884e-4ac0-837f-60efcfbe8bd4/download/pm2.52023.csv",
    2024: "0ffc0ce3-bad5-4daf-9223-8212b165ac15/download/pm2.52024.csv"}
PM_PCD_DAY_FIRST = {2024}
PM_PCD_CRAWL_DELAY = 10.5
PM_BMR_STATIONS = ["02T", "03T", "05T", "08T", "10T", "11T", "12T", "13T", "14T", "16T", "17T", "18T", "19T", "20T",
                   "22T", "27T", "50T", "52T", "53T", "54T", "59T", "61T", "81T"]
PM_CORE4 = ["59T", "61T", "54T", "27T"]
PM_OM_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
PM_OM_LAT, PM_OM_LON = 13.75, 100.50
PM_OM_MIN_HOURS = 18
PM_STD_CHANGE = "2023-06-01"

PM_SNAPSHOT_RANGES = [("2015-01-01", "2023-06-30"), ("2024-01-01", "2024-12-31")]
PM_SNAPSHOT_SHA256 = "6d60e4759d125f8c8d190b4026eab16244f482c654dfd29040579069cee0c252"
PM_PCD_SNAPSHOT_B64 = "".join([
    "H4sIAAAAAAAACnVdS7YtKwrs77FkQ0X8zH9itQgC1HNfNe6p8mXu9IcIQYiyy9db+eSTXX59zK8vK/Uxf6PJN1AaTX5jyjcrSlN+"
    "Y8g3BKUhP23lUzzTVn4i8snEN0V+bc+vodT2RElKlKzmjmfdfjfnJ4rfzfmTMr+G2qXMnyyJdi756SyfbtQ3y29UaxPaUuU3h3wT"
    "X5nWsj3tHXtzz9/s8k18ZXb7inwq/hXr0YyvjPnbVb6FN3eVXy1avo1X7f/+1izfQn/XLF7HijowFhJj0ad8Ha3pU37WLvvX7O9v"
    "tMlejDZ/2ku0tBcfGYmRsbG1f83+/lT1s3/N/v6sZvvX7O9PdX7DZ0Lnbxb5JkZ7FpulbKfVt2MGdVvL5JsoTZXfnDPGcM6fLv3s"
    "n9Wgv9H1s3/N/v7WKN/qGIlRfr2HNPVefqImAZgzlZ9UoRxIlZ80oRxIkx/eqi4x5Sc9S7382phfQw1tzF+d+tm/Zn9/tZfP/jX7"
    "+6u1fBWjVGv5bf22vbfVps/mzR4U/dVZPvtnnyi/2vWr6E7t+qtavooJqlp+rcpXB6qu8mtFvorpakV+9t+9VEf52f+rGNq6i9fg"
    "0jLLr5UZXynzZyLdMLRtWQ2Tv2vVOjdRu/1u/uwLXoGUXxX5avMSmzKzKU+j69avoud1669Z19C9Zt17nqELA7+zLizvQrO/v2bj"
    "iLFstfxa0w//7O+fr2CdjlinNsMNc9es62t+Tbyz9ixLtr5lfuIrWuZPS2qQYnqofH27HrKSpFaSn5ZpKwtv2nBK1iC/ugTyIF9F"
    "KafBetRmTF+bP2sx2znKT+pM2ZyQTWqeJr+m82uor+n0kV8x8iYgrRwBmTkr/hX2r5m4COaof3VYyxRv9q8u/TUVSHj/mq2TZfpP"
    "vw5NZ/22sek2Aq738BXTe71Ca9szq92+IsqvVFWMRP+q2kynYI2JkeCYYSTW1xS/G8tLPUvdR7d/rdsqXehR/0SWr+eFkq3nuT4Z"
    "aPW0r2j8bpi8rOjtXt6WcdqSI2ij1BdmrH+1rz9j1srCm/1rZfkIoj4bwToWvmlvxrMYXfteRauxjlYu1FV8BXh9tgLeMRP9akUN"
    "whHs0eraJdspv9rEVE3/apP8JPWCukoSX5omgr6I2/RSydKQ1Cfiis27booNXdDogpV6lqb/rn91ctpHdkFzACESOUjKQdo5gO8z"
    "K3kNVrLlvlAKpQFxQf/+TNiCcvZpMKGiYCk1q79pI/FO30oBWSvVGd/sqfhsqKfEm9ZbTHvUh7b0bMv7JvVzd/08JMVFfEvxHmFL"
    "yb6jR09vbVw0xgWLHwJii7/OFaM0ow8afZi53Kemau1Qrej7zr73rMFqx/xpzJ/JhGjIxDtHI8fTFtwq+U3W4LOyFhQYa7etw9R4"
    "LZxbUx9URHK2B5dkKI2eSkMXF3/T9ZOin/3r9vcnzdQESs2ela9tf1ZcvcxC9eKjG8sPLcNXXLWWVK2UecHmJOU3y2c77Gfbd53c"
    "JG3/bBJL1lZiy1XTKEf9LNmSb3Lh++ip/l1tUBgaY7klVs02lRRrqBX9WWuj/bQIZkqcbUyUd6FC1FCIs4Q0WodGysrQv/Kw8k1r"
    "y8xVM/+RAJoLHebC3zfvVYp1snKd/FmJrx5ITcO+hzqmAtZUwDaemloI/dPo37tK/9UmZ+2pZu3skUu/9ejtX8/6zMixEteJ/qrZ"
    "cK5lK9eQ6+Ne/mrgP7PyjMvI1T1iY9LQH1py2ygug96yRhNkhPS4xiipMXLGJrcb149yWt291WbYQrLMsA2N6JJspklDqbW/a8h1"
    "oObe8OjVtnJ1rL99wOjmWL/z8MhZM1McEtmm/lT0U6wqFf315WabmS5mnpQ0cgrGOvQO5Wye3edp57uHYR5Szl79v6PvkM8hqWkE"
    "djbNvUojFeMCI1UkRlBYw85vau616m/6CrA3/Xcav9spLzuMFaWx4rpMqfFt1bgsuZ5I/b+XG9q+pzQz3hd8BTO/1s+0qLj0mNm9"
    "1ifLzcTlBjNG1wxmMwplHae+2H/9mj/TGc/070h0ka+j9i7y027uMWazmyGqX8e49GW169chn7L019v6Okapm8a3ls1omXQNo7Hr"
    "r5f4XbedQheAgv6J7adrcadotk9pmqVKW6KFLSF9fYJn0q2+kiNhfRf0r3+yxd1v1GDuN74p+U2rb2V9e33iI7+XO6TdTd3yZw+D"
    "e+rPzFG33mBue6HLi5GAy9tzjjB/Ev0L+aShLai9jai9NzjQcP7lJ0PCtB6CkXej30ZeesAp0ucP4AkdboNT4EADTjGHO1ttUEuJ"
    "3orJpzn3Ltf2zTbjd41uWg83rRfB/NlfQcllyUqQpZGun9kLmvbCLqjBRoAyqCGD+H+arTanpiZMINkHEZdPHxeTz5VQx5o/rQn0"
    "mAtnbXTnq7gbStBpzZ/BMXQu1WyJ+c3lEIk9mwFI2erQdC4xm9kWc4amQsqb/U1dJ9B1fYWL2q2+Ga5ttzVmYJEDQgaAlRk9Kt7q"
    "gLyKj0vPcXlLc3IeAJWNCZkwOZlwC7kabQTfmdaowbQwZEUCdul9wtW0X8/f0PINB6fUACj9FDKoVX99G4SEGmyN7ZWl9et9AfDq"
    "XzeZnxIabB4dKdCRmBHJ3lrfZoI+MsP6EzrrGs46bDfu2rRuR1i3sHR6WOGmd33/c0tb4tmi7TbSdsPupNydIMkSWhGzomnBzrR8"
    "rQaDH7wGm3cbZ9efNko2JuJaUX8G9Cl+p7v8xpoE5oZJSM03q/5aW7mj05WmntAfRgj7rRAA6DUAAINBHRwwGNSgvQFNO2xubd2K"
    "612Tz/Wp66y1fqOvb+Cbo6/frvNb6sDn/G3Rb0MzbNHfIEjYv6Hicu1fmRwX126T8z5i3tGHHXDAazMA6PQ+GFxq2nLELtNlAU60"
    "/Wj5myXexPrzWZlKsMV9DtMa+Ux8p/RZwX5kQIXrz2nSmmulEyBtCZBOjRmb1vf1jeZ9XwBPdftsym+KfBN9nyK/ufRbGKVpfbD1"
    "4D2yvcrskB1AE7TiSq1YZ2q++U9JsYqb/f2rP0tCqaaFtyTcbjZKoJRNSsI5AjgHcNxMOK466Go1lL+lLWlPSGqi7prI9vce+zvW"
    "7Yh1i91wBAAM4K4EcAfw3fW17U4z9zgr7Zwj24v5Fd9TVQ0ghyYyGdwpL9vGWkNeOnXyCPsT0u/SCog59mLT5ZiHGfNgI0RPVwq9"
    "OgChtvpVQhMB0i45m8W1FC3OQs2nsQJ2rgBrZwl93bHnpNVlPbIV7LpAbd2utJfWn90X47JidP8ET3ruFp0tG6E/3UcIBABrc6Z+"
    "6UIbE3sc9gelFQQg3kdpuOxGIKfQtim0bd796JUC/AbjCW1K70Xce9GZu9P8gxFBX6/Q1/BsND2bF2B88ZwX4pMVfpXQ+5T0Pg1v"
    "T7d/Z+UGjJjh2Esao2nOKxVfDcXn21E40DClWppSPRHhLn9doBcQe13Dls6guZR/cMnHgV5ZWoQSNCGBmZ2dBDI0nCUM4AjX14c6"
    "XPs/Tuvj5pibutO3Fgnk0/yhkr51mdkF8S70xEH79FLPkqSH/k/YI7zUQFMVXmqzv+6TS+KnVnvN2mt+pcpvR8O27W8fJHoHXJRm"
    "xSjE8nNcd6LGM59Nj5RQxZqRMWc+mxmfItzA5itc2d3QDP12+e0V/9+GCqCUvWVDpQPypHSGe5QwVCu+JyUhXCXY6060EjZ1t1kZ"
    "kHLJU1cAfUC21TeF4S6nuhGfABdALEnU20aormgnJjhLAVi4jJqLO3rUrjRvvIYwdkS/4Y55QbzpG6gPsYFmJSgHqgr1cb56GzCZ"
    "91a9ZdVH0ICVEaPUn5IQlD6j23PM7Nlq0WpoAA1D1kZCW86D1d7u3xFs8z5glRf/io1E/m7I82z6KPHZvIHGSTCRgC7h8p2gkvRr"
    "POtCvWz1JT0wnHv0HYbzyNqtf/kVAx64BfIrlHd1KeZaUELNt2TVlTNt9c0eb84TUeS8a0qBbS0yYJgoQayR8vm0TGwbyG8CUIs3"
    "0Qduc/xmjz6gVHvWXhJyVdevthSznQF7x9yWe42NFSOhJ5ZE3TvD2XDl5NuOOmTXWkhkOWC2HjivJ7h3YE57c7arvqtH7ZlpfXqk"
    "Prf8HTb8/9O/dtZfQMr5pslS62ynPerRlO1OF2Wn09RZCW9JrBTUDfMigh1SIzQAo2HmfFWu4XH233AAExgmDE64XvPNnjLeyt/5"
    "kn6N9AFHXVbHLZ0lpBNyNQZaTXlsLaTT2jl6rHaNMMzRGa9EJJRvo2Sr3U0k40ZIg7mmbhCao4OvAE6D0acEmGBgu4GWUh3goZuV"
    "YYmYIw4HCg7SZZKtcgf4Bp3mlVbDTn2iZyRcy4eZR3jZoL1aUvPEuLhWGn9lNVdYxG65ps6bnbpUUuZmal0EN3Nu0fce9e0AATGC"
    "S39a+qd40xzjIQPgBSDL35AG1w0Qxl9NN3vIYKdWOhqktEubtdFSz5Y/ekgqJJpf8XAY9i0DGnpKlo0EoIVTe7t0FMCumrDDKARH"
    "MbfGgSAIWNIRcDCva6f0GKh66sOKM/gHIw/X2/gYE7utWTxrYsUN9sj3+uHsheqQ53DLdTcY9AO1S4veAnRs7iqqA3YdAJW9Cceq"
    "8xmsiV2ypAlI+vzBUdNYAZhJSEgfFlaIuTXXTev61HsLDtUCi0nBmjKXnDNd7Ssj3rSv1AZeljpc0dLqgc7K3cjmTzpbhtEdjS3r"
    "xray2llD+anEN7WrQ2Zo57Df1Qb3TMHcgMuT8imrwSUCXPTTNuAYK8ImuhqgBQXHA45/8XkoLi8LkmVAn6Iv3wDbCqVlb/ZqkNIE"
    "4DMAGgPg9d+puCT7vAuh0uoyUTh/qK8bPNkMvLLSJj9vxdzCSe2o3ZxYEdYH93r63A4H4YtJj0ZbxDXYcA+C9IXxVQNcqTVcImXP"
    "lDoLRzRIwQBwat/rpUTLDAb3VsNpnoCU2LI+4V4PwAD4pn+lEYhGWwx2AJjnK8BmzNgusEwBfLcWX2mSUoB583HxN+H8KqCMAXcX"
    "I1ijBoPnFKsD0tMav2Iwqrb8Zp0uWfgdoCizutEy1bDfc6Vaj6bPe3EY3NtpMGM10Aq/GwS+vWU2gi37Z4wrmSbf+IpBewsQ+QAM"
    "HrCYtyVAORsJg3E6QHhbAcY3HOCIqmnf3+jtG2jLMEC5mESjZL+ztelSbqu4G6yG35Xym7N/E6tjNoNxBqB1k3XT+iPWpunr2ukT"
    "wHo51nxjgNPlrJKWg75DzszPaGGjRwBpADoZgvWLdhYEGXT5yE/fSSDlBvsN+++YzdHJfRy5Avq89CDsHl+NlTuJr8Y+sTZ9hUNH"
    "DujDWKlPO1sF/y5K3WHpgQBLsM2Gg4Ci+Yz2S/evTN+11deYOCToJQQ/W/gu8CHTr0EAHixLe2YBnd64ivGVKbGvgHfXYF0MJzuo"
    "872Gh6tJmuHvqrBH8P50xTct0GXBwRF7DnYuX5tzOszYCzUYfDpNi7aGnwifwDTmjh0ogEX1oE1zSVbC9Qtag7voKklwCapFWslm"
    "zdPXncYzdXBmy8+QX3vLXHqQN2Etz/UtWtErHP01bxe2z9v5NIf9dEnkNrfXy5IoD85S7kizxVfLis6bGu6psE19d8cZTVyno+LL"
    "t1+a6dzSbbvH5oOSbRdp6pgwLShLbOKSKDw3f0ZKXLABW/UQg4AnKGg0mwcj4iE+4MseZ7CWpCAqFH2IaxigjaPkZnoYmXAie5rw"
    "UxPT5bOW8X9TKU0j9tP1ZnyNcvOLuv4FXESCYtn05vSEO+HGDYz2TpMMW3ptCWuoO8JuiIyDNnvU+4Vt4GrPLBmolcbbBbG0ktyc"
    "gAQaejToCJylSn6K+LI6TCQCGURcWSojHVqDe3qWApbShInGDTrUjTe3y3VzZ81KM58twlkOh0wHjYhZT3d7SGCdxLMHZH659HR3"
    "z6Y7XWtDBrej8AQdtlN5uXlMhwToFk86ye4gLYI4FaPLGghyTI4LQFp7c7HvDSXIxIYzv8g5c9RzEkoALGvPwCHyVi8CeyN/Z6zw"
    "jfpYA6mn+7Cp1EumvvPNXZKDuPjmwKwswhoS9QE+2/HMIJ3iWO10CKLXaIu92Wr0D67bjrEOJYn6wB7EN70GWzkbfV+E5Db6sA4X"
    "dOZY9xLPmibkGPX16NEOlzZbbaOk2b9ZMZscJanxFYB+PaRO6X56yWo4IyHc8nysL4ncGS2wHm2HaZ/6Wt2QrO0Bguag5vZYtraQ"
    "wTWT/eOS5Zw6jGBjjzAu0GcEjymfilZE3wn0L4cORz6zKArnaHMz7veMEWxaXJsV875wZMKWNJriQjBiMm1YiJQv99h7/ztkLYdz"
    "zhwWiqdPmJUgZl5DLH5vClFvb7RKYrZUGmfCAtN0hVJJcebv5j3tQYb2PmCKcqiL5jRsnqc4Xyl3W4wkqP0WiZZCUOZv7w/fsM4d"
    "PRfgOEr7KMsNG0BmShEbfDq6fZfaWPdt1tBkmw4r3jTaPAzKiRK4bpXyhhknD3q7bLQazS/lt+q3osFWNRvM8U/FHBEgF25pCN1R"
    "gOFH+7MdqthLM3HVzZAMKmXVjH543We8QdvtZ7Ba2ZwmxACH74fLzdqxYkT0QMGbVkPlCnTBy9Vp+pRmrU8hvjl8L7EdoqK0GSHv"
    "UbKIZ43OYcyvN02HVa5jW4/utFsJrlX3o1zL7C0G0DR2uZk6WsgBxcJCDDCVHXDakgPhx4Y4zjO25lgtbSNoj4ZxIPjmdDxtZYlm"
    "5XbKIrGvRYpWh0e9PNS8KnzM5SQNC19DpOyUoJqHi1kGTXCCDvKZL2uEGLepF96E5wjh69M86h7PQIHZwDwX0JK+OyhTE35y226A"
    "gjqRv5sYzkBHhxuuDaSED+37tVFzas1fqhAeeA6JctKg6DPe7CQ/wLwA+U8lvtlJU8LmD0/OFL2ECYHfoZ3uUTumu0D/kd6BCiwP"
    "pXNFLTe0bPOYodqvdrZjhK0LUY4NsOmOGRslqZws8dl0RKtV9shx9w38Z7nBuzysP50S1hzvnaSBwGP9ppvNf8YzzaeiGV/xzcr8"
    "2eYG0+YcYYcAYWQAA7NSp7/rbVHz9TtkaYGqOrTjpOHCSUOZFSMPR4X+YGgho8CEchQnCjWXT0nXZgMXw6paoaFEK3zM/YnJoGEg"
    "/js71Vlw2tLk2qS8O7lqg1ylewD12CBCjbFwTnbjVKfhdwNfGeZY1U5taSiSEbIGRmmY/9k7MJcFZBGK6FJnFZK16bPXUPegfO8o"
    "KdftzJGg7G7id6ClcqWCjK2xUrVVYJcb9EmQZFe0JWjWrmiDDk5bgI7VPkdiZuyVIT1eOxDsHiOP0fWSrWLUFyXtG0jtBuYy1E/i"
    "blAy19qgoO1vLeK91TcOAR6jO0rAzDhH5Tfbwlnf/c09f6vOb+Kbuz/zZyd/S/0GdM8YJYnAvo5gway0REaWzGHRHIlG3brT9rhK"
    "zppobt0QPxdoBsMZtXXQJxeiE4anKVaq9WFMx8XmN7v+jHo3sFKXKk5nW9/tme2nhjq40d70N8f+Fro0lRAaXgUvqm+IwXRlriNK"
    "Bq6PCZB1OhRNrtX6dOtvLmP/WWkN/Y2ywS+06dBfnxXQoosPvonfdXAPO+Df5dA3WbS+N17emvlgu8feCEU4AActHjPF6SJ6FwH/"
    "LsCAooObFTaIuuKZAYa1xHQCeB+pRDRPqC3fEmSzPvcHeyhls8X7uNspm7b41ozRDo+X8RDQYBSs02BB7GeP1IrF4Rg3CxCxsjgG"
    "ZFD1N/cAKXl9ywa3bHQIlN+krY/PGVkjNhywp3ITw8muUmgwBFYxDoFlhAeLcwwujralaY9NxQDy7iDcOoEmV1jdQiEDUPPCJi2r"
    "x8aIcIfGbC2qdd8YYR35du7DEEDb8u2npPFiLDYzNSVUG8KiWNAG04L76qVN5q34nEsy1Sb8fCmDEoBtuVYA8gsq/3j24AQzWL2A"
    "FhhLtmPy1A4odw8mLfAOY5RcBV9+9wrkKWxWjPXK0tB8szhO06Pv+Ir/bjIwuVwNKc24lM1VLhWM8yQ7TPDXdTqmu5O3eliwhcLZ"
    "j6GYPisOfPcoyUyqmnsU2Iw07OBrA+iS2AHdiOMe9UeVbno36VRcWIXV19LvbuHrhvK0kTgzdm1GAKxr9N3s/J3jAv9JcptkH1r2"
    "Yac5bT4Aj8y7Vrj8Z7iiKxyjRvxxpb82c94nw1zN9dVEuDh8OXHvLUcXBl+LzT0oC5ua5nbE4Mdo+nJHCjZrqOl6tXE5pkFQ2qRB"
    "5NzCIGr3/OnO0kz0ZfN05cyS5Dk31kD0bB8iVQ8PC9jP9bvbZbbjm16yRtd2Cc9e7k3bKq3lch2DTMPv9faMULvboevChGIO6Eu2"
    "TQPLz5dm32wrP6ia+LH+y7Ns9VonoDKsnBHuCyEdNTE2nj54XK8jm2ddOmlQ7h61dY9e3dd49X7DBVcXSkZrOAXnzV5uSOAFq8rj"
    "L0JQRwgxIKh9d0jnvdj6KdmC2tdXLoUIZs+OaYBiCw/KAanEmS7wLybaB7cWes7uClkRiyGHtyuVRAwoNnbBq07r8J2xVrdud81i"
    "IeJQ+VQys4BhY+vMohXB2oXS9d8eSh2elvS28VvSLfb1dOaX9znnaMWhKdZWvM7u46kr8qveiBNYEdZmi3oBbi09xZJMzVp5Blaz"
    "KOd4LioqTzMAG8/TqoNJorgSb8Onli3g5fNjC7342q6Veq3nq53HHr0Il5RpNeADnQANnq48o8wJCzjHKlryNDFyOsSwrqTnctCD"
    "k4jJXn9bFUdyY6SIq+K35Gh7vdAEVq8LmQfpnMWLE0gPxAVy5773YeolP/DuXnZ3abWzEDgHgiJ8qt6yCLF3KxUc5JPmYDuvcd3r"
    "HIr+AMGrnR8yDsTVtLkBey2Yrfpn8vQIRckQMqTPMIMKwwUtFIdWxHu3IpTCzorDBux7P+zyWF5UB1a06eGWA5x6OebGl+3IEbOo"
    "oBmHpmddUALfneqiJGxJkZIBXtUH25Agj1ckM+D11AHICsTFZ91XN4dqcViEJz3gdoibt/5lj6WeL+MYpqMDVrSdpmp+GcdLaj5t"
    "haBKFv2MALt/lHOsRRtnnCnwMHhzTBiot31q+5eDiNkAHVU/xhbx7cpYNBV9DR4vh91py7CWxL9svq34cV+z8U29D7eTK3kJY/tY"
    "kc5EuNiAVVnuH43zdPgJUhyZWslk41OcMsZZdOBrvVe4A3XwBKbDkMaCskOJE+wte6p2/o2Uruo8HNnuutjLOKHiSHsFg8NN4eqN"
    "7LTZcXaQKJgHlq1oRyeUi3cgwYVMZ3lWEg4sluvNgJvcnbdXHcr0E0osRiYe774dOhHuS9MPn2/KBgen7xx24yDVll2At+xAjH3Z"
    "aAHLOVD2dJMcNtlfxZebDyzS/Awn3FTnF8URY+uRSPp5NbhdkmI2CAB59x0BqsB4bdjBQKjeX2c8IW+YSywIXtN9v+pMJhymrJzQ"
    "4nBq85fBVmT3J5rR2wbEWMmXIru8jiPtFLPOrFSLPbLzzvV8me6wTyhkEhRUL1YynzlWfebZpkrOynRkrjpREv5592KRPOwL2RAk"
    "wOo+sMhUpxPolXmqy5LvTQBBVb/ZjT3ljEh72Xxhnj6uHRyp3oYPrGcDUK33y+Aw+acAtomAtGhFy/k3PeefVTQDKmab1U3h4vN7"
    "xVwqWZTNrcVKKpMOoCtYC3oU43BQWLaPs8NCcQy0EvpdG3BIdQALOBhIIt+0U8yjh8TCoBs7JtS2GHS/+6csH6DlwKv+qV5AQxte"
    "HEV/Y9kBZy/u5RV1f7mRoecvI5mfnQ4f/mUb5+0sOaPcAYVymBv1Lhz0xtPlFLfiwKUz8n6z1GxVXU5fLv5ycN4mi8y9cIqz1hwN"
    "9GgDCKxElYcfibSXq+F0glOs6KChohsMPT/l+1tzWgpDe7rr+o3dwJs2sLTZecPhSpVRoNEAs9Xl4m3D7r9FKrvpBwmroyeIV/Lp"
    "XJnOpy7yXLaLCmMQ3VnRVrRzefSqKl1ply88BZdn+hpcMNoC3mEzsDTYX6BlVOZsRmzWhPzqzi/XlYT9SsrE8JMZlQ4Pj21UgoCk"
    "EdTpsTtmx6kX7ONj5cnLuB2zC/SyUK8kayuehnGySBL3wJwVB7cnrwhLcrUzC3YgvefLONbjmCaeivf3qne1M2XLM3Xu/FTkrqkk"
    "GTCayx4hkDKuopyXT24UdqFXj35VDyCCD8VW4fwBzYDJHEs9KyIDum3udJp0c5jFy9WIz4Jlm0IXYrp5xNnrRajENL+yqE5z82G3"
    "3Agyqu9W0w8h81g1UgNy/+Um0iiTvuPAviI/CW1eNLe8onoYIJjf9RQDa5OzNNolDCVzH8RKkRZmAIK2Tc6X6fm5YvRZcJypDnq6"
    "LW1CW7/iISaY4NPNadei8O22H2cKed71LMlFvln2KKJq8TR8MJJxSDOxoq3usCcX0/3MZ5XZl9fp/j2SmufnMWXip2hcQcH8wMI5"
    "w85TJ5UHHBi/j1XG5B7Vg7DgSlJyDB661Vdh0kLNHpFMhYOGBAlYFJ66Y3+DzNL4cjk4BrmP4XCTFsZkSzUCCMcINB5x2O2LOTN6"
    "7qFm5iGjJovLg75V82UQN31wzFIlMy7628+SNJd7jtxhNzkftK+65NEie7rIseVYYaP342CpgtoR4OXGGCvqPL1YsxjHpysj3HXH"
    "WvCDyeMU7ek62owcDM7RRXWqhJb6EbNOShjXL5DOnkUhYsXfLnk2AsgzYQKy/HTfqj6SpoXaHNdGcDn7HGeXvtCTcZoM9b6tUkng"
    "02Qj4Di+3E/ausowLZmIEMKV6GAIoRAEooiGTC4HPpqfwcanCPVGseTxWpgQyfqL3jPZIIrr4BOxK66zwUrCkqkYrpErSUmqF7Tb"
    "vTj0uL+MQ9ugANgj+d+HCqcwNaFyK+6TYaUScif7C0Do9EYOvkyqsviXVRltQRFoGjltGEvNjIaNqMOU/NSI+CaLChjIVB1+uxIQ"
    "jJfnyi8Hf1P8aRAVT6siJxzGajmox+43IvDVX44keI2DUzxqIlmRZaZBwRR5iMl2ISLRqBHUCiyHLKtZs8HjnJBrhfmSfZVE79Sp"
    "bujO+tWyPh/UzO4XfSXDULwefUfC+moEVXaun/QIMfMkNUZfXYZ9JKgUmuag0qSLZvT9NGOUfDouUIyAe2mf9xZrpGj0p2hydqPF"
    "zP4bMztHjkymiiwpFW2c/pA9aB1g1oPu6G0LtNN1gD21xRi9JbZrOqD6Uwwcx1HOLl1ZLIjkbS81tTwJywuXPsCzdWphcgememjM"
    "4BDC5rXsmR9yhPh8lakeGjO99lPUw/qMYtdTXAy9eXExQTW/vFfm9bUicvrV7HcggyzKYe5bcXIn4G8XyYlXX6miGjNSkAWMl996"
    "4QK584zTOJJpAK2IGGR2AaYqDTv7n70SggQSrs4O8mbg2I66gWUTuwKE8qeWhGQ5Xa/JOZvnjTQ3NeiczTPr41Sf1wsi3vQcOla0"
    "E0/dz1f6xQDESvy3821zJ0nRn8Ku7TtbNSSd9sbkOTR0GvPJ8Mh687zQkXWb/fUIrReN4iEjmzEkfYDmKeQitVdrZGOPbGQcE1HO"
    "EZNMxMAuwNPZjJXIb2NqIJF8eZY0KBvT7OjK4lzwW5r/1mw1S4bUN8c5bKbT/eYeLxyFk00rZGM5Z86eWmS7+PZls2+AbNPTheJj"
    "1c6wy+mgoYpk1LKRuX0JY6TOOsDQKdFbL27JA+1+8sxPKHeKCllGQqmzRFsNUELDMeYfMn55MwyRBKeTRRwtPS8bWwtnGlE0+EOL"
    "Hwi0E5lrJsZqcozj1j2HHee/jpgVslRY3LEW0CMxuNaCK90/1TUz1LfISVdyJDvTHYbEMsMTvwzW6IAtHl9ufgzNTHJLmNzBLUXR"
    "7Foi3fZyJX3Fx9l82kubuRC2nJRICNByLfhkHpks8wjwwVn8QCC9KTaSadN8nD3HoPvDmCMODkfDMo42z7Vls4DUoU4qs+L2w9YU"
    "b7ujYhTn6ZneMOaQtJhQw8LsbGm8bJKjLQRJ7Syq+slUTPfKDKLWKsPQS0nlZquMB6ubp86MBJVoM3FwSqzpjZW/RWYqV0Uuz54Q"
    "9FqSBjOFtNMRjdEADj5Ti9rTmc3AdOvMYtdM6gUNzEbuXAt21v56iumqZwbHUQVgt8kzZWsdVW8I+8glOQxkrDnORmKVBaqhFY09"
    "OXAWF0VDnMnv45QtrbgPpcm3LKBCRJK/RX85zobRDDn9LZngM4okAKPNijOZqQoYm+EMWqK9IQCvrSLLMDwqEgM03tnSuB81ZyGu"
    "CRIrhJCLPaZ7Eb7M2UfYMjaRkgBH2AyM+3PfD9gFSlUz8Ru3mHsWbEs9OyySNahfAcMejdoABEP47Yh2yXEuCye91VUQEGcLmVCL"
    "anmkrkVwIpX5I4TC6IuvbjuJ3mZ+qv2RDZL5SsrGLcDrcEvSVKxpmyEnT4s9xc0tyU0EHuEZ2HkiVVx0cQYeun3h8HUoCpz5Hymi"
    "lt4BfFTOfnFhoMTawBpt2J8iAebYCGw0APyMvXEkTausEGCkg1hc7I1hvJWrbJBZyV0SFxtwT2nk5pXYf4GFdX3MS7KA0p48RUSp"
    "d4qZffnaYiRSCRw10tojZuqZeSlml0HVrlzjzp3IQ4uYI80809xEQPPkbnWlNONv/RDOUUGX8VnpxfJlAzfDGhGH1K/Z3zzUEob6"
    "uRWFspFX0PAaHV4u0eIujUuuDiAbRtHVyKqPmWeGHFmmtAqC8Mc2ByEq6iWtJWaQxIkWd4b4QdjGK4jI7IDLtZJ0CGH400Ee6Rvn"
    "U6RrtPaAyDF0PBYSxpj6KX7s3TOhT0fmEq2mbPiFL97IXR5Xb5zzkOE9tTPO5ov3402MP2v/MKBirNY8RUl4q/HeILlM4n8sxnub"
    "+GNPAs30ADDUdXnch1WSvxIzSCwsBKmfNiM4sc/8yiPeVR5VP1fS77L7XM7Nx6qUdACL2Hl+/9COo4/pXgc6Cfk852FjCq6inmOT"
    "MQU8IBsT1NsplsRD4lNE68In5QHa1D96a+OIhTfPAO1ajRb+u6bizg9HF2DxOtDqSmPxPLP3t59zjeFHMwYQjawvKkBGZ6ukdLIL"
    "jQjj1SN1kmh82Xzwfcbq7f6FWzS8uxxhaIRo9GlD2flD3PF2wRgn2WHAEUR7PAPAgWHYwiZPkw52UvTpOt6dZ/N8d0s910Bk59YD"
    "ikQ9jQBVz9/Goe5+ivq4tvembU9be7+8nlbdM/AWwUK9JoTYa72+/Mrjny9jA6T6vCaTl5dVSYjqIieiuDLl5H/MPFDD8nwqIOAL"
    "pbrEs5QQE5CSx1OtzKMBL3VJQY+7aNpJShoLTH+7h0Z43elRMiIRxWvXwdU/57O4YkrfSkdqJQjRyJFoK8Tc85iSgh9rielEnVJ/"
    "Fh6lvBw5Ln+02/otZEe1z5bf6qxiLlytF//9Xrr1upGPYkXaHeZEnnXSnupstAxB9VeRU0KPSpCzdlkMsak8932UXCdoN44kXPqy"
    "a97+xAm7d7D1WihX1som51QQd/vJWQlRWEdc5WQXvXT8tdKh4+V5WQ5OGlfaxLZzSK6tEmik6PhlfblFN6relrJy5Q3hnhz3r4Va"
    "YAwmluc9Q2eZCFHt+SjBSxHLymR93GWz941ZJeYjabXeSmLPe1e9H9aVBw9SVfWniZcyavoO67JoRorq2rFKyrtqS7I3mpycuMRJ"
    "oKSOLEaiEkdgPG8CNz6XRYLaFMzQFaQQM0hQucWsIx/ln6G/jLRe8gQaJzU1MpcdTzqExlo9IcF1GaX0BS57T8uzE+hrP5j9w7S0"
    "4QhfrtCS5AHQNbgN+HU4qWnzXL6PQPfsI/Dl3WBn+g0utJeFrkkhoHkb/BmYxstj9/SEwBih29ScpLeQYxAgQWNeeCG8VDIlP1+O"
    "E3bwC+dJBu9uUwpRO57uTHP+z06XxhThQ3dUAoqLREpA4xczBrlDVk44HijmSmID5/N2BCcPewdIsDLrONzE5fROztg+RwcSSp9p"
    "dA/n7QQ2Y3jSJPJqKfxJwzsICgx2uqf9dfRxV8X5VIlLe/zpuhBQcZe67WN4klJOz2CcWzcxkusBvHlPZIL069H2szxWuf22HEfw"
    "yt2czk27nZvIdRw+R+CyBOl5VgaycdKMturu+G4BtWKsmFQA2AxPBLuaQP583WdCF3N/+tDN9dPaE6pRR8cD1QO2WvNpXz9dCZjZ"
    "UWek3FMWbRZ2QryGUpf0sSSS+nOOtGTUHF1Qp9OwiBORKbEQJJWE0hfhYa4y5aHjTghfcJpXiOgbzrE0BgcpHibgeBQRz2nHZdGk"
    "hTe/GsM5bBpusUNTGthMXHCYgZQn6oK8kQeJxJ0UhIgin+dMiQWqx5dtQmcKv2mVOFuZobAjov1Q+AI89sMBX8QZ1r5XqF22E5Gi"
    "fY61myVmDk7ruGzEcFlje44BOqsBorgWbIILioFV0MITQPIvh6gUcl9dzKZlYbQDzv502ua5xre8GctyndoJ5IkvT7txpekJlZB2"
    "GLsEb8mJHunzMtLejtQ5pjf2NQsWVlqJ2yFvQAYH/O6anpifIdyrBHyIy7DnSrTYlgYzbAJrZBSCRbtTvJYcDVkPuGgrJS5EYZvn"
    "kVjTseI0eCuCSViyR8h/esIOi+i4Hm22/LxMLKvRDrhYkp2O4hWh4pVN46CYFjcr9daxyFnaUnvr9FSWhriabufVaPjtyvvkWvPI"
    "GA/YoyhnwQqvVqHOaUzXgqhPFpn5BN1fmXWNwn9Dnktep3UBxruxmcu+QJaReaxxeV4u5yROYH7XGhR5QqzrZDVkxOYCn5wdlxuu"
    "X9Y2Dx5MBnLPHmEG59lDLxi+lb87nVsjPs79XTjyhu4NtG47o/EWkNxPJL+vHfuCnae4DBto7xtNZJqCoekyvHhwnBEMhKxdXs9r"
    "UAW79cIpq7ym6GFMjOuScbcB7YD/DfIVOTu75omJmIV9Xq5XVJyB0NXz5cWjRieUneuI81suzO91gjaPhPLLuDez3D7g7aiPk/cx"
    "zNjbbJfHARaekj0wWBo2RKnrQamDGNyyGTd62uLMuqa9UYYT0ZovjdFy/4Ubexgx8+1+W5lViF0IGnxaMpI7u5RHJmFdlxxnjcvg"
    "r4F9AO97pSCUPR6/hKcxw10Yr3/Q260ZHrevHNc7MNED18E9ujy29XjEozxQZVsvVHnonX8/RT/9cjeVLLDr6R8w8sL69HBBYw2O"
    "/Vibctyy6ajaznos44EX4BDXpxbZTy2XRv2DKKq+8HBJiuntg0Z3lqf5LKfe+iJ7F57aXgBVyj9I0G1a/9kFCFlc+HfTB48r43PF"
    "5r0/uC2IYvUBmtt8JuQaVGAh4wR+9PF+ENvYT2zj+lR/kaErUWUipv0ZG1nPnPxxLK42G75fxzOQ/cWNQGEk3PAiYaZuS4pJe315"
    "COuL0LTywG/XipIX03bkhA2uaun6WAn4o+/SO3sHlOffUEZ/BuLCjOwSpH013uDGxP+WHEhzPTzBW4DfD/Y3djfWA3eKPqC+Laqs"
    "va4D3P7F94U4XzvzNQ6Qu16E+y9mv07koHkWjZvm+CfS86LyUv6JfPxRcvICN22kzrOMUDNCH0UDvW2Gs64dE1v0USV2Zr9dgQtL"
    "xHaG/SYz6gG2Qv2+EapbsZenk329kQiHAvfp8kGF2p8Y0zogUX1R8MZ7nx5NvfrTzyuSIA+AhNPwI135ogcTZYiXTeL6Y2rP3FpO"
    "cACnWdoTOhjlqSeml+kUQttWcnvPysZqbU+wp9VkbddzTVirbMY+UFR50OT+R4/rP/vHbe6szPgbSGNELZjzoZ6Ajehvp/Yp640p"
    "vVExa6I8gck9b711R9uYV2Om5fNwJ0ueBwz26xU4CQL41XyeE2jtXLftGB2oDcGucuQQo9hObH+vFAucNEwSnx+TPy93R2QZvoAY"
    "1xOvWJn8lLqGHPvmmXZHqvdeHnka690p9FZSHtI6FkIcMQxAUQ8PEifhxsFET4oQ7oOgRP9HCDzC5y8RQWZ+2exBJgAIHIjX5AQf"
    "8ULj2smEDu+n5IkPGJ6S1x7GMQ2mNGqVd8Z7GpngT8vBU21nZ0an9MnaQUz1pb3KTZn1LO9n8UznYVwIYjIPGi+z7cm+nS/SYxH0"
    "eYhEk4fpPRwg1xE0St+Nj5vLUsohenqoPpqhkgmswged5RTLQVwYsRj9iS0eD8bDG/OhZaxyxupc2RUUUt7hE4RanvoNNytwa48H"
    "xH3dCe3UU1x+5chFmryfqp+/vOiY8xTtWLMcBAJ3vOwkTbY/dMyTVwMuuOQ1nKzo4gT7AbXLoSlOMKXPbXzEfvAnI/PNnaiJIbUG"
    "oK5sRpyBxiwwhQOVzSYuwk8ZBXw3nFQGEdD4an6biEF3SEpZAq0xjixOkxN6b/KQF4GXz1sjxnVUZFheEU4EaS6PrckT4QS761BA"
    "2srEIQFkXh6qaF55SyUj7UD+BCQ4koIUDjtnEATEU9Rz3QfB5u75Jr4giNcR5EWgUzpScurKy1YCcamHC4Uj4Af4sfSDRwg9Oe3B"
    "6uzUPlODBKJWL6ru8vldV38PeNNIFLu0qPbHyA8Skmciijxi4fpfcTVlEmDJnccTGh6aztSbBPw46Jo5dcIjPxCaBzHOZn/lR4qN"
    "d55oH07ezxsH8qP2HCsiWycso8bdJFnT4NWyguTdd6QHONosMAbq2DayGHlxoiK5sRwntbe7R3FCujk7E2fNCUYiOHaUzHp5vfPf"
    "4HF59teLNhbZxy+YTw97bTDBcz/aa/dD6i5OviUU20ifjtMfxmudiTUbFNvGTSZ/hkqe4F8QHa+BvAYDQceaUcY4ShAjd+6yZ6QB"
    "MxYc4HfGwLdcCT91AtPjxLfuUApvrT8SeiMdQx5mkr4w0B38o0K6uLi6bratgyY9rb12LiMImyy4qbTrefFgq6R6zMOi0IcSoPIy"
    "9F5sYMlz1Auh38OKnNxh9tGao96L+4YKYI2vY0eWR9jtUEZfGUgbLyHcIg1Bnm+8X8zzwhjEL5Yw2BIj42VPFNKDeW7k+d7Op+wY"
    "QluHH34SK/iVPvfSxz5fz05uzSg1JNYP3VyS83IG+sorhmO9enztY5gtDt4HvBh7F/m0N7VlPuCyrrzVJPyPfhgoujKPY4TnEa3X"
    "nP1bMZyrjJw74IA4d8XgG10Uoj9cwYtM0uQ9N0SGwT6703VKzhTwPgffynrR1ZU3sgYecPHh6kV7+u9lxQztzVn6OEZUr4E90GQv"
    "/7JVLxIp0ZGDI205JNj0B/cLU8rLOg7i4wXvXuQ4XXllQyxGHjWOTSyGhQceA2WOk5V6ziOUJ8Z/XQUVA77qA1WUa0O4GE/h+x9u"
    "XV3/MEjlQCSAlfsDgN7EpJfNruWV5PKwbuJU/T7KZ5cneKPz+a0exoPqP2vkJh3p65iWvCk9HHqRpwt6mPCjPG6i6EPTEnlQHn3J"
    "t/XcKBM43TXdsxxSfayv+eJHB2wC3nbgyGhGexxxtwb2C1A0edatnPSPyUVd57j0fJ3i8lBxA5S+ar25fv/25w8r8ugLPz/zjrK8"
    "OPMFCFyZSJL0+qLfF/W4vvjvXzj4D2NbHkr9eAM7/Y2Z/AFW5Qm/rHkkofF+sPPukAN4BFF8vz046Gnj4Zprf79aERdDH3FNhGm/"
    "hl4kYdFrUP+s3PmopisQJW9AReSR5C4P8tZeSii+vN7Zq8+XLzH5owOHvHHHl10K6tLLIx+vtPYXX7unqzzH2OUPY1teRqxkPsTY"
    "3a7DX+OPXf8SQXQ9YdclDyf7bzziDZ5JeWIZTZ+9XstDtQZK+ZLOLwZwnOi5enRFYQOFin3zlY3+IqvysjRFXqRbH6ZlyNUtdS//"
    "M8bZseLHsJeTO+QiIl9k22vrn5JXxiVN+TKS3xXX1zPd9Q1f1ItqGaPxRl8uQ0iZ5Y1uq8ixbTyuHGm1U57bcxLgBpYZE6vHsL+A"
    "dI0DeudQ/wXhmAPFPIxBPzo0AriPV1i9EpQiAFB4YS+dL+Pe8ZZjeJO8bJf0MnM9L0N3nrxI9Ke8Eo6G8hKltNX9ZmCvaF/EU2cz"
    "PCT19xjdOon8w8IBY+xw70aSk4CrtZmmbLuYptUZRYX5H+jHhffhR37yEFZ1L4A3Y7d6DnC5P4Xz8psUz4pDo2BBDZ55L4eWWt2n"
    "ZzpI1Kun+8UJNxGYLfAg8hBTZMrZJ50PaROe1AVSFwkfCq/NbJmlBskx1NNR+ZWQceVIJFCjlxfZx/a4043FkfC63XSP/GKb2aN3"
    "cr2HnLQ6DuQnaFGZrIoOo2fvBS4+2N+VtwYhW/CVdpNXj0UC8+3MnmCpMl8Rs463cu5/W8fnDfOPEah9edMXZYpDd48kD8myC+PC"
    "Q4ojD7NkFzTur2BRPDnmzB7hLLa/jLPJ4plwWyVmM47kSCbIA+1oHQ+x0kEeKZPGUbZUEv4ygBcZpyiH1lY9x18/4l3K6QKFPzh/"
    "1XPsKlHGCjAbt6AxpcMiaZVIP84IH/pv18xYSkIzojErxdtvPfFxBqbud0DjqXqKNOE4n6v/KO15br3wbGNzwMeTCcn0+24wzuq3"
    "tPuEIveLMuPhBoSVUVB+Cvlq2Spxv8lzJTmllSQwTgqzvFlRJHPsNk+sDqT/4jfH8XkPpCW7LtJeaww7sIUunqOjOOUx8HgkEPmp"
    "DIfOChI9q10y7t3vmxe6cJyNthjgfUHmECN/qme30vr2N27Sor6C5EhKDu7+Xs6Ord/Q9VsD11NZca7y29K/7TKJC3waEi+75r8W"
    "O22k8gC0F1XLk2wd3GmUE7jjqRrenRrBzvHH7TingHHwaSYFcJSbPQkrKIJC1TMtdjlTZvp5n21Cj+YnD5UJiAEl6U/XiMgGsm8P"
    "idwgiANUhgWQTRaJj/XkfrH7pnjGH/ci9e0E34Yj/yCeTnLBrRk7FYUw04KcOaqSbGAkIRm4gJ6f0rXtPwdW1kfPBCZGhrZsyYcs"
    "a7/TSWDNbiHbnnei2ku/Vdq3fHCmwW7Ns+hGtpOW6Wssa/DFMzY2Py4+PGbAHfUyxWh3SM8zsJbql5+yViGhh4+GmT2Ie5zo0wnr"
    "eUBYHnbsjUm+0UWI6HqSCYRi5NMrtwDukK8nZPTGhy12wUttibPFZQ6BO/3lVupjEu9xYFW50zEhPixvCOU6q9MvQN5tFQCnxFGR"
    "wKQnAt9IlD/MWtfAh4Qd/EiaW4iKaG6aJYO6ULnIgJ9Hd0RPJg0T0QtlNQr+FQgw/vpYsXAsZzTyXTAuYAEWm30fOqSfRqgqyf33"
    "GhyU56B3F/9yJGwpfp1hxGqWr6OTkuVOJaEMNh6D+Y4ex72M/K1tfNdvZ3mY0yqHaNs8eLH6iZaXJ6Tfzv0VLeJpT16Rm99c1pPR"
    "wg5uXVmSypsdosg9ofD4Lgxw/mEDr9crJ1B8xTLGvONpN1XajrJIT+eirbQniaLfUH+kJ75C+vNEj0ek6b94B+1ZdPfqln8WOy+6"
    "y8NmDE9w2K/9COep5v1l3F14fI2HOL7OibhY+5q/FXI08J98uoEVSKxfh3rWF1jrDbMMxm5m1guHqKbTCgithePpVLjunxonFUMg"
    "CQZHjawI6AdfrvTo/an0Q2e/uVLeZtCujH7F307yBP23tRHj9TZLI21wHayAOTsD7THEuyZWgPt+/eUZ95d4RWMzyeJOnAHFmrAY"
    "6veXpb4YWiUH3b88moeuWO+cL5G68RRfD30F5xGJoj2nkJ9P9Kfdg1M4j/WJduYjxmgg0dM6iZ7m9nsg1/gi3tQtJDpdA7efbttw"
    "p+u66na7zyAutOjHSa9xZ+1yJVN5iqD5whkel1ZvhkVm7TSdT7ddmSOz59NVPTGdd6HL8M0aRuynZTsLY+O3Ojc3XO+C1Tstr9f+"
    "mJ8nU6JZB7tf7Fn8t63zaGULr9xoNQgTWo/aT4Y5F16cjdbI9oqah9YjJdr2M6su7XavxjAjFHcleQqpbfd1+kiuypN44u5/93N6"
    "MOW/pptmwMidbnjC9Aw+ag47eCXDHRMrVvfZ+fKUvN8iKAwY8voFhw9JwKb3dzLLmX9qjJ/tcjDGbMOrbvX5y0Prb47+zYk5mrp/"
    "Ouy22P0xDZRfk4OX297s4HZt1pk60kWlNMYTXW+sThhNcpUhX6+v37wnU87CMZDNF/tqTHXsS3LxtnOvCGkYocxHbgRGb+kzhw4Z"
    "LCUGx8EB1jt4VLh7myuTNK5U5lDXLu29Mfjl/W2De6gXpTH46MXa3qNKwnyAPkcSyda9IlOMAEN69Bcz2H3KWnMAZ+3cy64EnuAN"
    "4YqBj3AlrD5XX8BVkIFnx0bgx42u/prv7BMqhIauxY7LXuWjrYJLjRe60HX77RcT4t3H5lHhnrsVrrX0/pbYrTg4i7fG+QyuKPrs"
    "z0pWoGvvVWkU7eivE/wlzAA3EnxCtR/vKbh7O9Y+mBUGlVBURn9kw/ZQUCZ7/tYEgdM9eILIFXKrlUYRd9j6HFA3UUGy9R0iqrgi"
    "BIJkNiGME66UHS5ADQF2F4CaYdMI7ClmSA3kU2bGGBD1M/umb3yztgsvHZD0tdCm3zISHtD+mZHeu09o284obBI7jlvmXtHsvCvC"
    "+7s2EXVfoZbVHcldufFF4rKR4g1ImfO7mZHa57fHnuJd2NPPBlc8Be/CNL/Nrx9vdpi0u68xeB0RdV3npcO+Aa3uPMfIjhg536gK"
    "eFkRRRTXshr0RytI8p424sCOFWSPPE2AhFx5XvPhjkkl7i1ue7ef9OqNtP1+kHUjoQoyyxmNhNHOWHXGU2i69JPMO2gYFvXYDuyH"
    "FeRSNypJ+9355OK0af+SGW61f5uG2kYqG59rGFew4lx1N1pT/KzZWmAsHPswWmiSvz20VH0oWjGWAoOKG0erfJ73ZuNYB0Uk5Gnz"
    "MJHLUx8eKaFp2DqTjo0QILe6djbIMoK7IioVqUjwnd15vsc/UzojnprF8fIikOp55paEI3OcFx5dox3YI24+fRAqHZmaYWfIv4/Y"
    "iLCsf0q2B0ytVdUNXTtmRLOXhzR8NCNdCzsAVoTlCPX2x8UDLYcB/v6pFKGoM6IX32BwgGlO46CIxVJr1mNf5lON0NvI9veWxrY2"
    "xhYl5QzcjJrIGAKR3ow6niMEKVqsaOZ1Jng6KIcrIbh2iWV9Yl46GA7WFHC4APxyEJYkGQe8OBfF/bgeSJiyKbcQPpxD5DpqDFrW"
    "HIzll6q0KzzIzUr3nXpl6zlnwp/qmSHlJcD1+CHgx/iHa0Hum5WSC3pBzUGFI0VvL3LqrBynK/i5G0V1hObGhLQZ+5jfGlzPGMvx"
    "b+qZPd9741rtONOBl9n38uYhKjzDOLLN5Vqaobo0VQ4WUM+K8CMOTZw4ojwuEhAOm6TWE95spAS6yoRLegK2PU6GZmZBF8D2xcEg"
    "SHrPpzj5W3PHgCT0XHBtHB90cHV6BzOjGtfBZkhWk7iB3dUlvUdiyJXiGauz+W8xCytXiY0GG5nUvJE8vqAsBVBtVnnLpzh/cvYT"
    "kCb4NER9nu6b0epfnrwOPVKBNbL8tofdYiFoBBKdFdLynobRzoUW0+FGW1MFF2fD+FMv2h6Ia4TzqQdsu9+NEawr8SssGkN21a9F"
    "WamNcP3KdK2Aq8UZY595J84MZGsg+ofTKSZiXswDJ6jI3CzHvabfLzPfm5jibmnx4qB4T781hHdzl5nXX4COwS7UA2aUc/uq2Qvm"
    "i20iW8tjR2H/qgcTNu2j5fG9zbPAI0KjGNjePdSweD+1/9bsUNAn3WwxJQODyMXMPKd6+M6FUbjB3xJ/wuExx3HboUDanoCtyfs7"
    "eTOAeSLFLSBkyqt+pcfOq+aDzY+7HZbHu3g1+/KKlpyAHiHhWU7yn80zFdvb3MjIdwHu0aqUZ0911T8eZ3Nw3XeMPXgsxJ17oHHL"
    "/Ui/YsLPr7mI2ljBF6xos/k3SHnRfAYbM7n6LMAXHD7OvCX7suitC9hq3CoffpdWgEaGeVuIw80QBG3M8OzEY5iy3e0FWY2GNoH5"
    "ykCTvzw3AWMoGXQBZ7HYDPGTWpo4kHu2y1HPzoxbOzkjcO/oZVZmczqOlBxXeEYgYqR1jJf1eD+XY7F5hZl/ORMk9yyCljtit3Lf"
    "139bNsEMb/Niqnh6P4u5gAihyWTeFcxvXwOYiizxiPR0D8aaYYSL6jwXd4Xho+AIjcNRtkLh3nmbbWCx47fokWcYI1pjRI+Rk2Ir"
    "dJ7UEyaErgKd9rLdyW5ELzqxdoIokxwKAgPNG+mjgYM9yNDv+CJ6pCd/MI8MEX20sTL4TYgvNh7OoeO4DxulYTQ87NZCBTmvxxG1"
    "MpyT7q5GrwPIZZ4C4qknN048HYoeB27x8mh3/iL5fQ8A9X+3GKvjb8UAAA=="
])

def _pm_decode(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp874")

def _pm_parse_pcd_csv(text, year):
    lines = text.splitlines()
    hdr = [h.strip() for h in lines[0].split(",")]
    rows = []
    for ln in lines[1:]:
        p = ln.split(",")
        if not p or not p[0].strip()[:1].isdigit():
            continue
        a, b, y = (int(x) for x in p[0].strip().split("/"))
        m, d = (b, a) if year in PM_PCD_DAY_FIRST else (a, b)
        rows.append((_pmpd.Timestamp(y, m, d), p))
    for i in range(len(rows) - 1):
        if rows[i][0] == rows[i + 1][0]:
            prev = _pmpd.Timestamp(rows[i][0].to_pydatetime() - _pmdt.timedelta(days=1))
            if prev not in {r[0] for r in rows}:
                rows[i] = (prev, rows[i][1])
    out = []
    for dt, p in rows:
        per = {}
        for i in range(1, min(len(p), len(hdr))):
            t = p[i].strip()
            if t and hdr[i] in PM_BMR_STATIONS:
                per[hdr[i]] = float(t)
        v = _pmnp.array(list(per.values()), dtype=float)
        core = [per[c] for c in PM_CORE4 if c in per]
        out.append({"date": dt, "pm25_pcd_bmr_mean": round(v.mean(), 1) if len(v) else _pmnp.nan,
                    "pm25_pcd_bmr_median": round(float(_pmnp.median(v)), 1) if len(v) else _pmnp.nan,
                    "pm25_pcd_n_stations": len(v),
                    "pm25_pcd_core4_mean": round(float(_pmnp.mean(core)), 1) if core else _pmnp.nan})
    return _pmpd.DataFrame(out)

def _pm_load_snapshot():
    import hashlib
    txt = _pmgz.decompress(_pmb64.b64decode(PM_PCD_SNAPSHOT_B64)).decode("ascii")
    assert hashlib.sha256(txt.encode()).hexdigest() == PM_SNAPSHOT_SHA256, "snapshot เสีย"
    df = _pmpd.read_csv(_pmio.StringIO(txt), header=None, names=["m10", "md10", "n", "c10"])
    dates = _pmpd.DatetimeIndex([])
    for a, b in PM_SNAPSHOT_RANGES:
        dates = dates.append(_pmpd.date_range(a, b, freq="D"))
    assert len(dates) == len(df), (len(dates), len(df))
    snap = _pmpd.DataFrame({"date": dates, "pm25_pcd_bmr_mean": df["m10"] / 10, "pm25_pcd_bmr_median": df["md10"] / 10,
                            "pm25_pcd_n_stations": df["n"].astype(int), "pm25_pcd_core4_mean": df["c10"] / 10})
    return snap

pm_pcd_load_mode = "snapshot_2026-12-12"
try:
    _r = _pmreq.get(PM_PCD_BASE + PM_PCD_FILES[2015], headers={"User-Agent": PM_UA}, timeout=8)
    _r.raise_for_status()
    _parts = [_pm_parse_pcd_csv(_pm_decode(_r.content), 2015)]
    for _y in list(PM_PCD_FILES)[1:]:
        _pmtime.sleep(PM_PCD_CRAWL_DELAY)
        _r = _pmreq.get(PM_PCD_BASE + PM_PCD_FILES[_y], headers={"User-Agent": PM_UA}, timeout=60)
        _r.raise_for_status()
        _parts.append(_pm_parse_pcd_csv(_pm_decode(_r.content), _y))
    pm25_pcd_snapshot_df = _pmpd.concat(_parts, ignore_index=True)
    pm_pcd_load_mode = "live"
except Exception as _e:
    print("โหลด คพ. สดไม่ได้ ->", type(_e).__name__, "| ใช้ snapshot ที่ฝังไว้")
    pm25_pcd_snapshot_df = _pm_load_snapshot()
pm25_pcd_snapshot_df = pm25_pcd_snapshot_df.sort_values("date").reset_index(drop=True)
print("คพ.:", pm_pcd_load_mode, "|", len(pm25_pcd_snapshot_df), "วัน",
      pm25_pcd_snapshot_df["date"].min().date(), "->", pm25_pcd_snapshot_df["date"].max().date())

_om = _pmreq.get(PM_OM_URL, params={"latitude": PM_OM_LAT, "longitude": PM_OM_LON, "hourly": "pm2_5",
                                     "timezone": "Asia/Bangkok", "start_date": "2022-07-01", "end_date": PM_END},
                 headers={"User-Agent": PM_UA}, timeout=90)
_om.raise_for_status()
_omj = _om.json()
_omh = _pmpd.DataFrame({"time": _pmpd.to_datetime(_omj["hourly"]["time"]),
                        "pm2_5": _pmpd.to_numeric(_pmpd.Series(_omj["hourly"]["pm2_5"]), errors="coerce")})
_omh["date"] = _omh["time"].dt.normalize()
pm25_openmeteo_daily_df = (_omh.groupby("date")["pm2_5"].agg(pm25_openmeteo_mean="mean", pm25_openmeteo_max="max",
                                                             pm25_openmeteo_hours="count").reset_index())
_omlow = pm25_openmeteo_daily_df["pm25_openmeteo_hours"] < PM_OM_MIN_HOURS
pm25_openmeteo_daily_df.loc[_omlow, ["pm25_openmeteo_mean", "pm25_openmeteo_max"]] = _pmnp.nan
pm25_openmeteo_daily_df[["pm25_openmeteo_mean", "pm25_openmeteo_max"]] = pm25_openmeteo_daily_df[
    ["pm25_openmeteo_mean", "pm25_openmeteo_max"]].round(1)
print("Open-Meteo: grid", _omj.get("latitude"), _omj.get("longitude"), "| hours:", len(_omh),
      "| first valid day:", pm25_openmeteo_daily_df.dropna(subset=["pm25_openmeteo_mean"])["date"].min().date())

pm25_daily_df = _pmpd.DataFrame({"date": _pmpd.date_range(PM_START, PM_END, freq="D")})
pm25_daily_df = (pm25_daily_df.merge(pm25_pcd_snapshot_df, on="date", how="left")
                 .merge(pm25_openmeteo_daily_df, on="date", how="left"))
pm25_daily_df["pm25_pcd_n_stations"] = pm25_daily_df["pm25_pcd_n_stations"].fillna(0).astype(int)
pm25_daily_df["pm25_openmeteo_hours"] = pm25_daily_df["pm25_openmeteo_hours"].fillna(0).astype(int)
pm25_daily_df["has_pcd"] = pm25_daily_df["pm25_pcd_bmr_mean"].notna().astype(int)
pm25_daily_df["has_openmeteo"] = pm25_daily_df["pm25_openmeteo_mean"].notna().astype(int)
pm25_daily_df["th_std_24h"] = _pmnp.where(pm25_daily_df["date"] >= PM_STD_CHANGE, 37.5, 50.0)
pm25_daily_df["pcd_exceeds_std"] = _pmnp.where(pm25_daily_df["has_pcd"] == 1,
                                               (pm25_daily_df["pm25_pcd_bmr_mean"] > pm25_daily_df["th_std_24h"]).astype(float), _pmnp.nan)
pm25_daily_df["pcd_load_mode"] = pm_pcd_load_mode
pm25_daily_df["source"] = "PCD data.go.th (23 BMR stations) | Open-Meteo Air Quality (CAMS, 13.75,100.50)"
pm25_daily_df["is_imputed"] = 0

print("pm25_daily_df:", pm25_daily_df.shape, pm25_daily_df["date"].min().date(), "->", pm25_daily_df["date"].max().date())
pm25_daily_df.to_csv("pm25_bangkok_daily_2015_2025.csv", index=False)
pm25_daily_df.assign(year=pm25_daily_df["date"].dt.year).groupby("year").agg(
    pcd_days=("has_pcd", "sum"), pcd_mean=("pm25_pcd_bmr_mean", "mean"), pcd_core4=("pm25_pcd_core4_mean", "mean"),
    pcd_max_stations=("pm25_pcd_n_stations", "max"), om_days=("has_openmeteo", "sum"),
    om_mean=("pm25_openmeteo_mean", "mean")).round(1)


import matplotlib.pyplot as plt
from IPython.display import display
_pq = pm25_daily_df
_pq_val = ["pm25_pcd_bmr_mean", "pm25_pcd_bmr_median", "pm25_pcd_core4_mean", "pm25_openmeteo_mean", "pm25_openmeteo_max"]
print(f"=== pm25_daily_df: {_pq.shape[0]:,} rows x {_pq.shape[1]} columns | คพ. โหลดแบบ: {_pq['pcd_load_mode'].iat[0]} ===")
print(f"ช่วงวันที่ : {_pq['date'].min().date()} -> {_pq['date'].max().date()} | วันหาย: "
      f"{len(_pmpd.date_range(_pq['date'].min(), _pq['date'].max())) - _pq['date'].nunique()} | date ซ้ำ: {_pq['date'].duplicated().sum()}")
display(_pmpd.DataFrame({
    "field_name": _pq.columns, "dtype": _pq.dtypes.astype(str).values, "n_unique": _pq.nunique().values,
    "n_null": _pq.isna().sum().values,
    "min": [_pq[c].min() if _pq[c].notna().any() else None for c in _pq.columns],
    "max": [_pq[c].max() if _pq[c].notna().any() else None for c in _pq.columns]}))

def _pq_runs(mask):
    d = _pq.loc[mask, "date"]
    if d.empty:
        return []
    g = (d.diff().dt.days != 1).cumsum()
    return [(x.min().date(), x.max().date(), len(x)) for _, x in d.groupby(g)]
print("ช่วงที่ไม่มีค่า คพ.:", _pq_runs(_pq["has_pcd"] == 0))
print("ช่วงที่มีค่า Open-Meteo:", _pq_runs(_pq["has_openmeteo"] == 1)[:3], "...")
print("ช่วงที่มีทั้งสองแหล่ง:", int(((_pq["has_pcd"] == 1) & (_pq["has_openmeteo"] == 1)).sum()), "วัน")

print("การกระจาย (µg/m³):")
display(_pq[_pq_val].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T.round(1))
print("สรุปรายปี:")
display(_pq.assign(year=_pq["date"].dt.year).groupby("year").agg(
    pcd_days=("has_pcd", "sum"), pcd_mean=("pm25_pcd_bmr_mean", "mean"), pcd_core4=("pm25_pcd_core4_mean", "mean"),
    pcd_stations_mean=("pm25_pcd_n_stations", "mean"), pcd_days_over_std=("pcd_exceeds_std", "sum"),
    om_days=("has_openmeteo", "sum"), om_mean=("pm25_openmeteo_mean", "mean")).round(1))
print("ฤดูกาล: ค่าเฉลี่ยรายเดือน (ทุกปี):")
display(_pq.assign(month=_pq["date"].dt.month).groupby("month")[["pm25_pcd_bmr_mean", "pm25_openmeteo_mean"]].mean().round(1).T)
_pq_both = _pq.dropna(subset=["pm25_pcd_bmr_mean", "pm25_openmeteo_mean"])
if len(_pq_both) > 10:
    print(f"คพ. vs Open-Meteo (วันที่มีทั้งคู่ {len(_pq_both)} วัน): corr = "
          f"{_pq_both['pm25_pcd_bmr_mean'].corr(_pq_both['pm25_openmeteo_mean']):.3f}, "
          f"ค่าเฉลี่ย คพ. {_pq_both['pm25_pcd_bmr_mean'].mean():.1f} vs Open-Meteo {_pq_both['pm25_openmeteo_mean'].mean():.1f}")

_pqfig, _pqax = plt.subplots(1, 2, figsize=(15, 3.6))
_pq.set_index("date")[["pm25_pcd_bmr_mean", "pm25_pcd_core4_mean", "pm25_openmeteo_mean"]].rolling(7, min_periods=4).mean().plot(ax=_pqax[0], linewidth=0.8)
_pq.set_index("date")["th_std_24h"].rename("TH 24h standard").plot(ax=_pqax[0], color="grey", linewidth=0.8, linestyle="--")
_pqax[0].set_title("PM2.5 Bangkok & vicinity, 7-day mean (µg/m³)", loc="left"); _pqax[0].legend(fontsize=7, frameon=False)
_pq.set_index("date")["pm25_pcd_n_stations"].plot(ax=_pqax[1], linewidth=0.8, color="tab:gray")
_pqax[1].set_title("PCD stations reporting per day (23 BMR stations max)", loc="left")
for _ax in _pqax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
