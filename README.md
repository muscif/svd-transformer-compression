# Machine Learning exam
- Embed:
    - BERT (bert-base-uncased)

- Classify:
    - SVM for linear separability test
    - Random Forest as a baseline
    - Linear layer
    - Deep Linear Layer with ReLU

- Compression:
    - Sensitivity analysis (which layers are the most compressible by some metric?)
    - SVD
    - How to choose k?

# LLM project
- Embed:
    - GPT2
    - GloVe
    - Custom-

- Classify:
    - Linear layer
    - Attention -> ReLU -> Linear -> ReLU -> Linear

- Compression:
    - Sensitivity analysis (which layers are the most compressible by some metric?)
    - SVD
    - How to choose k?

- Other:
    - Save pretrained:
        - 16-dim hidden layers (native)
        - 16-dim hidden layers (SVD-compressed)
        - 1024-dim hidden layers

# Results

## SentenceTransformer ("sentence-transformers/all-mpnet-base-v2")
### Frozen

#### sst5
##### Uncompressed
1.45it/s
Epoch      L-Train    L-Test     Accuracy
1          1.4651     1.3674     0.4432
2          1.3048     1.2716     0.4614
3          1.2291     1.2195     0.4859
4          1.1850     1.1914     0.4832
5          1.1565     1.1739     0.4850
6          1.1358     1.1624     0.4886
7          1.1205     1.1523     0.4877
8          1.1087     1.1494     0.4932
9          1.0992     1.1417     0.4932
10         1.0916     1.1394     0.4959
11         1.0842     1.1364     0.4995
12         1.0782     1.1350     0.4950
13         1.0739     1.1349     0.5023
14         1.0688     1.1315     0.5005
15         1.0651     1.1299     0.4995
16         1.0611     1.1313     0.4968
17         1.0578     1.1290     0.4941
18         1.0546     1.1277     0.4886
19         1.0519     1.1287     0.4914
20         1.0494     1.1278     0.4877
21         1.0463     1.1288     0.4932
22         1.0439     1.1296     0.4905
23         1.0417     1.1280     0.4877
24         1.0397     1.1276     0.4868
25         1.0384     1.1295     0.4896
26         1.0360     1.1285     0.4868
27         1.0342     1.1290     0.4868
28         1.0326     1.1292     0.4850
29         1.0310     1.1285     0.4823
30         1.0291     1.1299     0.4841

##### Compressed
95% threshold compression
layer 0 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 686
layer 0 output.dense: 3072 -> 768 (full rank 768) reduced to rank 687
layer 1 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 683
layer 1 output.dense: 3072 -> 768 (full rank 768) reduced to rank 678
layer 2 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 683
layer 2 output.dense: 3072 -> 768 (full rank 768) reduced to rank 672
layer 3 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 682
layer 3 output.dense: 3072 -> 768 (full rank 768) reduced to rank 668
layer 4 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 680
layer 4 output.dense: 3072 -> 768 (full rank 768) reduced to rank 665
layer 5 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 682
layer 5 output.dense: 3072 -> 768 (full rank 768) reduced to rank 666
layer 6 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 684
layer 6 output.dense: 3072 -> 768 (full rank 768) reduced to rank 668
layer 7 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 686
layer 7 output.dense: 3072 -> 768 (full rank 768) reduced to rank 670
layer 8 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 688
layer 8 output.dense: 3072 -> 768 (full rank 768) reduced to rank 677
layer 9 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 686
layer 9 output.dense: 3072 -> 768 (full rank 768) reduced to rank 682
layer 10 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 684
layer 10 output.dense: 3072 -> 768 (full rank 768) reduced to rank 687
layer 11 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 675
layer 11 output.dense: 3072 -> 768 (full rank 768) reduced to rank 668

1.50it/s
Epoch      L-Train    L-Test     Accuracy
1          1.4722     1.3852     0.4142
2          1.3306     1.2978     0.4432
3          1.2597     1.2542     0.4496
4          1.2172     1.2258     0.4732
5          1.1891     1.2063     0.4759
6          1.1684     1.1949     0.4814
7          1.1531     1.1863     0.4759
8          1.1407     1.1815     0.4777
9          1.1307     1.1774     0.4768
10         1.1227     1.1742     0.4832
11         1.1156     1.1721     0.4814
12         1.1092     1.1698     0.4859
13         1.1043     1.1698     0.4814
14         1.0995     1.1684     0.4823
15         1.0951     1.1678     0.4814
16         1.0915     1.1674     0.4850
17         1.0878     1.1688     0.4905
18         1.0850     1.1664     0.4823
19         1.0811     1.1651     0.4777
20         1.0788     1.1655     0.4759
21         1.0760     1.1679     0.4805
22         1.0737     1.1654     0.4814
23         1.0713     1.1659     0.4805
24         1.0689     1.1660     0.4859
25         1.0670     1.1663     0.4814
26         1.0645     1.1696     0.4841
27         1.0628     1.1687     0.4814
28         1.0614     1.1658     0.4787
29         1.0595     1.1670     0.4732
30         1.0577     1.1671     0.4732

90% threshold compression
layer 0 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 619
layer 0 output.dense: 3072 -> 768 (full rank 768) reduced to rank 621
layer 1 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 616
layer 1 output.dense: 3072 -> 768 (full rank 768) reduced to rank 607
layer 2 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 616
layer 2 output.dense: 3072 -> 768 (full rank 768) reduced to rank 599
layer 3 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 614
layer 3 output.dense: 3072 -> 768 (full rank 768) reduced to rank 593
layer 4 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 612
layer 4 output.dense: 3072 -> 768 (full rank 768) reduced to rank 589
layer 5 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 615
layer 5 output.dense: 3072 -> 768 (full rank 768) reduced to rank 591
layer 6 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 617
layer 6 output.dense: 3072 -> 768 (full rank 768) reduced to rank 594
layer 7 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 620
layer 7 output.dense: 3072 -> 768 (full rank 768) reduced to rank 597
layer 8 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 624
layer 8 output.dense: 3072 -> 768 (full rank 768) reduced to rank 608
layer 9 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 623
layer 9 output.dense: 3072 -> 768 (full rank 768) reduced to rank 616
layer 10 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 618
layer 10 output.dense: 3072 -> 768 (full rank 768) reduced to rank 623
layer 11 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 607
layer 11 output.dense: 3072 -> 768 (full rank 768) reduced to rank 605

1.80it/s
1          1.4746     1.3886     0.4096
2          1.3318     1.3017     0.4414
3          1.2624     1.2576     0.4605
4          1.2215     1.2314     0.4614
5          1.1944     1.2140     0.4678
6          1.1751     1.2031     0.4696
7          1.1606     1.1945     0.4705
8          1.1484     1.1898     0.4741
9          1.1391     1.1838     0.4714
10         1.1307     1.1802     0.4732
11         1.1239     1.1792     0.4759
12         1.1178     1.1770     0.4814
13         1.1126     1.1771     0.4805
14         1.1088     1.1737     0.4796
15         1.1038     1.1747     0.4741
16         1.1000     1.1744     0.4732
17         1.0961     1.1780     0.4768
18         1.0936     1.1751     0.4723
19         1.0900     1.1713     0.4741
20         1.0874     1.1726     0.4832
21         1.0847     1.1719     0.4805
22         1.0826     1.1746     0.4805
23         1.0803     1.1728     0.4732
24         1.0780     1.1751     0.4805
25         1.0764     1.1720     0.4777
26         1.0740     1.1735     0.4787
27         1.0710     1.1698     0.4741
28         1.0709     1.1726     0.4768
29         1.0687     1.1733     0.4750
30         1.0668     1.1747     0.4768

70% threshold compression
layer 0 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 415
layer 0 output.dense: 3072 -> 768 (full rank 768) reduced to rank 414
layer 1 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 414
layer 1 output.dense: 3072 -> 768 (full rank 768) reduced to rank 399
layer 2 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 414
layer 2 output.dense: 3072 -> 768 (full rank 768) reduced to rank 392
layer 3 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 411
layer 3 output.dense: 3072 -> 768 (full rank 768) reduced to rank 387
layer 4 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 408
layer 4 output.dense: 3072 -> 768 (full rank 768) reduced to rank 382
layer 5 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 409
layer 5 output.dense: 3072 -> 768 (full rank 768) reduced to rank 386
layer 6 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 412
layer 6 output.dense: 3072 -> 768 (full rank 768) reduced to rank 389
layer 7 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 416
layer 7 output.dense: 3072 -> 768 (full rank 768) reduced to rank 391
layer 8 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 423
layer 8 output.dense: 3072 -> 768 (full rank 768) reduced to rank 404
layer 9 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 424
layer 9 output.dense: 3072 -> 768 (full rank 768) reduced to rank 415
layer 10 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 415
layer 10 output.dense: 3072 -> 768 (full rank 768) reduced to rank 424
layer 11 intermediate.dense: 768 -> 3072 (full rank 768) reduced to rank 402
layer 11 output.dense: 3072 -> 768 (full rank 768) reduced to rank 412

2.81it/s
Epoch      L-Train    L-Test     Accuracy
1          1.5285     1.4780     0.3751
2          1.4445     1.4160     0.3860
3          1.3927     1.3763     0.4078
4          1.3571     1.3511     0.4169
5          1.3308     1.3310     0.4332
6          1.3105     1.3190     0.4351
7          1.2941     1.3087     0.4351
8          1.2810     1.2968     0.4478
9          1.2688     1.2933     0.4432
10         1.2593     1.2869     0.4496
11         1.2512     1.2807     0.4487
12         1.2436     1.2800     0.4505
13         1.2375     1.2778     0.4432
14         1.2309     1.2714     0.4496
15         1.2259     1.2722     0.4378
16         1.2213     1.2671     0.4496
17         1.2169     1.2668     0.4432
18         1.2127     1.2640     0.4496
19         1.2085     1.2651     0.4450
20         1.2051     1.2631     0.4405
21         1.2020     1.2614     0.4432
22         1.1990     1.2642     0.4369
23         1.1959     1.2605     0.4514
24         1.1938     1.2589     0.4387
25         1.1910     1.2606     0.4332
26         1.1895     1.2586     0.4414
27         1.1864     1.2569     0.4450
28         1.1846     1.2577     0.4387
29         1.1817     1.2634     0.4342
30         1.1809     1.2591     0.4423