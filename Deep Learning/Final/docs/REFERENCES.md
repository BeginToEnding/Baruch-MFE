# References

## A. Asset pricing, anomalies and factor construction

1. Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273. https://papers.ssrn.com/abstract=3159577. Cross-sectional rank normalisation; dominant signals are momentum, liquidity and volatility.
2. Chen, A. Y., & Zimmermann, T. (2022). Open source cross-sectional asset pricing. *Critical Finance Review*, 11(2), 207–264. https://www.federalreserve.gov/econres/feds/open-source-cross-sectional-asset-pricing.htm
3. Chen, A. Y., & McCoy, J. (2024). Missing values handling for machine learning portfolios. *Journal of Financial Economics*. https://ideas.repec.org/p/arx/papers/2207.13071.html. Cross-sectional mean imputation works well.
4. Kelly, B., Pruitt, S., & Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics*, 134(3), 501–524.
5. Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.
6. Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance*, 48(1), 65–91.
7. Blitz, D., Huij, J., & Martens, M. (2011). Residual momentum. *Journal of Empirical Finance*, 18(3), 506–521.
8. George, T. J., & Hwang, C.-Y. (2004). The 52-week high and momentum investing. *Journal of Finance*, 59(5), 2145–2176.
9. Bali, T. G., Cakici, N., & Whitelaw, R. F. (2011). Maxing out: Stocks as lotteries and the cross-section of expected returns. *Journal of Financial Economics*, 99(2), 427–446.
10. Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). The cross-section of volatility and expected returns. *Journal of Finance*, 61(1), 259–299.
11. Ang, A., Chen, J., & Xing, Y. (2006). Downside risk. *Review of Financial Studies*, 19(4), 1191–1239.
12. Amihud, Y. (2002). Illiquidity and stock returns: Cross-section and time-series effects. *Journal of Financial Markets*, 5(1), 31–56.
13. Harvey, C. R., & Siddique, A. (2000). Conditional skewness in asset pricing tests. *Journal of Finance*, 55(3), 1263–1295.
14. Lou, D., Polk, C., & Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. *Journal of Financial Economics*, 134(1), 192–213.
15. Heston, S. L., & Sadka, R. (2008). Seasonality in the cross-section of stock returns. *Journal of Financial Economics*, 87(2), 418–445.
16. Frazzini, A., & Pedersen, L. H. (2014). Betting against beta. *Journal of Financial Economics*, 111(1), 1–25.
17. Kakushadze, Z. (2016). 101 formulaic alphas. *Wilmott*, 2016(84), 72–81. https://arxiv.org/abs/1601.00991
18. Microsoft Qlib, Alpha158 / Alpha360 feature handlers. https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py
19. Cross-market test of GTJA Alpha191 factors on U.S. stocks (2026). arXiv:2601.06499. https://arxiv.org/abs/2601.06499

## B. Economic links, industry and geography (relation modelling)

20. Moskowitz, T. J., & Grinblatt, M. (1999). Do industries explain momentum? *Journal of Finance*, 54(4), 1249–1290.
21. Hou, K. (2007). Industry information diffusion and the lead-lag effect in stock returns. *Review of Financial Studies*, 20(4), 1113–1138. https://ideas.repec.org/a/oup/rfinst/v20y2007i4p1113-1138.html
22. Cohen, L., & Frazzini, A. (2008). Economic links and predictable returns. *Journal of Finance*, 63(4), 1977–2011.
23. Ali, U., & Hirshleifer, D. (2020). Shared analyst coverage: Unifying momentum spillover effects. *Journal of Financial Economics*, 136(3), 649–675. https://www.nber.org/papers/w25201
24. Pirinsky, C., & Wang, Q. (2006). Does corporate headquarters location matter for stock returns? *Journal of Finance*, 61(4), 1991–2015.
25. Pu, X., Roberts, S., Dong, X., & Zohren, S. (2023). Network momentum across asset classes. arXiv:2308.11294. https://arxiv.org/abs/2308.11294
26. Firms that look alike: Characteristic graphs and the cross-section of stock returns (2026). SSRN 7661378. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7661378. Negative evidence: simple neighbour graphs do not consistently beat plain NNs.

## C. Deep learning for stock prediction (temporal, graph, attention)

27. Feng, F., He, X., Wang, X., Luo, C., Liu, Y., & Chua, T.-S. (2019). Temporal relational ranking for stock prediction (RSR). *ACM Transactions on Information Systems*, 37(2), 27. https://arxiv.org/abs/1809.09441
28. Xu, W., Liu, W., Wang, L., Xia, Y., Bian, J., Yin, J., & Liu, T.-Y. (2021). HIST: A graph-based framework for stock trend forecasting via mining concept-oriented shared information. arXiv:2110.13716. https://arxiv.org/abs/2110.13716
29. Xiang, S., Cheng, D., Shang, C., Zhang, Y., & Liang, Y. (2022). Temporal and heterogeneous graph neural network for financial time series prediction (THGNN). *CIKM '22*, 3584–3593. https://arxiv.org/abs/2305.08740
30. Li, T., Liu, Z., Shen, Y., Wang, X., Chen, H., & Huang, S. (2024). MASTER: Market-guided stock transformer for stock price forecasting. *AAAI-24*, 38(1), 162–170. https://arxiv.org/abs/2312.15235
31. Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*.
32. Veličković, P., et al. (2018). Graph attention networks. *ICLR 2018*.
33. Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation (GRU). *EMNLP 2014*.

## D. Portfolio construction and evaluation

34. Grinold, R. C., & Kahn, R. N. (2000). *Active Portfolio Management* (2nd ed.). McGraw-Hill. Alpha = IC × volatility × score.
35. Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
36. Jobson, J. D., & Korkie, B. M. (1981). Performance hypothesis testing with the Sharpe and Treynor measures. *Journal of Finance*, 36(4), 889–908; with the correction of Memmel, C. (2003). *Finance Letters*, 1(1), 21–23.
37. Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
38. Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
39. Martin, R. A. (2021). PyPortfolioOpt: Portfolio optimization in Python. *Journal of Open Source Software*, 6(61), 3066.

## E. Loss functions (see `loss_functions.ipynb`)

40. Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, 45(1), 255–268.
41. Burges, C., et al. (2005). Learning to rank using gradient descent (RankNet). *ICML 2005*.
42. Cao, Z., Qin, T., Liu, T.-Y., Tsai, M.-F., & Li, H. (2007). Learning to rank: From pairwise approach to listwise approach (ListNet). *ICML 2007*.

## F. Further factor definitions used in `factors.py`

43. De Bondt, W. F. M., & Thaler, R. (1985). Does the stock market overreact? *Journal of Finance*, 40(3), 793–805.
44. Novy-Marx, R. (2012). Is momentum really momentum? *Journal of Financial Economics*, 103(3), 429–453.
45. Roll, R. (1988). R². *Journal of Finance*, 43(3), 541–566.
46. Bollerslev, T., Patton, A. J., & Quaedvlieg, R. (2022). Realized semibetas: Disentangling "good" and "bad" downside risks. *Journal of Financial Economics*, 144(1), 227–246.
47. Datar, V. T., Naik, N. Y., & Radcliffe, R. (1998). Liquidity and stock returns: An alternative test. *Journal of Financial Markets*, 1(2), 203–219.
48. Chordia, T., Subrahmanyam, A., & Anshuman, V. R. (2001). Trading activity and expected stock returns. *Journal of Financial Economics*, 59(1), 3–32.
49. Yang, X., Liu, W., Zhou, D., Bian, J., & Liu, T.-Y. (2020). Qlib: An AI-oriented quantitative investment platform. arXiv:2009.11189.
50. Wilder, J. W. (1978). *New Concepts in Technical Trading Systems*. Trend Research.
51. Achelis, S. B. (2000). *Technical Analysis from A to Z* (2nd ed.). McGraw-Hill.
52. Granville, J. E. (1963). *Granville's New Key to Stock Market Profits*. Prentice-Hall.
53. Lambert, D. R. (1980). Commodity channel index: Tool for trading cyclic trends. *Commodities* magazine.
54. Ehlers, J. F. (2001). *Rocket Science for Traders: Digital Signal Processing Applications*. Wiley.
55. Hurst, H. E. (1951). Long-term storage capacity of reservoirs. *Transactions of the American Society of Civil Engineers*, 116, 770–799.
