| Method | Bits/weight (linears) | wikitext-2 PPL | HellaSwag acc_norm |
|---|---|---|---|
| BF16 (unquantized) | 16.00 | 21.936 | 47.0% (n=200) |
| llama.cpp IQ4_XS | 4.25 | 23.653 | 46.0% (n=200) |
| ik_llama.cpp IQ4_KT | 4.06 | 23.009 | 43.0% (n=200) |
| zfq t5.0 | 3.96 | 23.129 | 45.0% (n=200) |
| ik_llama.cpp IQ3_KS | 3.27 | 29.333 | 42.5% (n=200) |
| zfq t3.25 | 3.26 | 25.827 | 44.5% (n=200) |
| llama.cpp IQ3_XXS | 3.01 | 40.382 | 46.0% (n=200) |
| zfq t2.75 | 2.85 | 31.671 | 41.5% (n=200) |
| ik_llama.cpp IQ2_KL | 2.81 | 38.388 | 42.0% (n=200) |
PPL zfq t2.75 vs ik_llama.cpp IQ2_KL: -17.50% CI [-19.53, -15.44]%; HellaSwag acc_norm -0.5 pts CI [-5.0, +4.0]
PPL zfq t3.25 vs ik_llama.cpp IQ3_KS: -11.95% CI [-13.66, -10.27]%; HellaSwag acc_norm +2.0 pts CI [-2.0, +6.0]
PPL zfq t5.0 vs ik_llama.cpp IQ4_KT: +0.52% CI [-0.63, +1.71]%; HellaSwag acc_norm +2.0 pts CI [-2.0, +6.0]
PPL zfq t5.0 vs llama.cpp IQ4_XS: -2.22% CI [-3.29, -1.12]%; HellaSwag acc_norm -1.0 pts CI [-4.5, +2.5]
PPL zfq t3.25 vs llama.cpp IQ3_XXS: -36.04% CI [-37.86, -34.13]%; HellaSwag acc_norm -1.5 pts CI [-6.5, +3.5]
PPL zfq t2.75 vs llama.cpp IQ3_XXS: -21.57% CI [-23.59, -19.46]%; HellaSwag acc_norm -4.5 pts CI [-9.5, +0.5]
