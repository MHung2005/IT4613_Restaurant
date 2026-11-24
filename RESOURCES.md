# Resources

## Knowledge

- [McAuley & Leskovec (2013), Hidden Factors and Hidden Topics (HFT), RecSys](https://webarchive.lib.cuhk.edu.hk/20210324144356mp_/http://i.stanford.edu/~julian/pdfs/recsys13.pdf) — bài gốc của ST-HFT: buộc vector quán với chủ đề trong review. Slide của tác giả: [slides_recsys13.pdf](https://cseweb.ucsd.edu/%7Ejmcauley/pdfs/slides_recsys13.pdf).
- [Hu, Koren & Volinsky (2008), Collaborative Filtering for Implicit Feedback Datasets, ICDM](https://ieeexplore.ieee.org/abstract/document/4781121) — ALS phản hồi ẩn với độ tin cậy c = 1 + αr; nền của ST-ALS.
- [He et al. (2020), LightGCN, SIGIR — arXiv 2002.02126](https://arxiv.org/abs/2002.02126) — lan truyền tuyến tính trên đồ thị user–item; nền của ST-LightGCN.
- [Rendle et al. (2009), BPR: Bayesian Personalized Ranking, UAI — arXiv 1205.2618](https://arxiv.org/abs/1205.2618) — hàm loss xếp hạng cặp dùng để huấn luyện LightGCN.
- [Zhang & Chow (2013), iGSLR, SIGSPATIAL](https://typeset.io/papers/igslr-personalized-geo-social-location-recommendation-a-27xapcj3kk) — KDE cá nhân hoá cho ảnh hưởng địa lý; ý tưởng gần với KDE 2D của dự án.
- [Felfernig & Burke (2008), Constraint-based recommender systems, ICEC](https://dblp.uni-trier.de/rec/conf/ACMicec/FelfernigB08.html) và [chương Constraint-based RS trong RecSys Handbook](https://www.ise.bgu.ac.il/faculty/liorr/recsyshb/chConstraint.pdf) — nền của `kb.py`.
- [Chen & Pu (2012), Critiquing-based recommenders: survey and emerging trends, UMUAI 22](https://doi.org/10.1007/s11257-011-9108-6) — unit critique vs compound critique, cách đo hệ critiquing bằng nghiên cứu người dùng.
- [Aggarwal (2016), Recommender Systems: The Textbook](https://link.springer.com/book/10.1007/978-3-319-29659-3) — giáo trình tổng quát; ch. 9 về gợi ý nhạy thời gian và vị trí.

## In the repo (primary for "đúng file, đúng hàm")

- `recsys/models/spatiotemporal.py` — khung chung (decay, KDE, z-score, fuse).
- `recsys/models/st_hft.py`, `st_als.py`, `st_lightgcn.py`, `kb.py`.
- `recsys/data/dataset.py` (`make_split`), `recsys/eval/protocol.py`, `recsys/eval/metrics.py`.
- `docs/RESULTS.md`, `docs/DATA_DECISIONS.md`, `docs/SCHEMA.md`.

## Communities

- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/) và [RecSys (ACM) community](https://recsys.acm.org/) — để hỏi/tham khảo ngoài lớp. Thực tế nhất: thầy hướng dẫn và các nhóm khác cùng lớp IT4613.
