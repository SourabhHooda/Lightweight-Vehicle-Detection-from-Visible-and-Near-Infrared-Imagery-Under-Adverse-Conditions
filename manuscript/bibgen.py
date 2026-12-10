#!/usr/bin/env python3
"""
Insert a citation-ordered bibliography into a manuscript at %%BIBLIOGRAPHY%%.

  python bibgen.py manuscript.v4/manuscript.v4.tex springer
  python bibgen.py manuscript.v5/manuscript.v5.tex ieee

References are numbered in order of first \\cite; uncited entries are dropped
and a missing key aborts the run.
"""

import re
import sys

SPRINGER = {
    "sakaridis2018foggy": r"Sakaridis, C., Dai, D., Van Gool, L.: Semantic foggy scene understanding with synthetic data. Int. J. Comput. Vis. \textbf{126}(9), 973--992 (2018)",
    "sakaridis2021acdc": r"Sakaridis, C., Dai, D., Van Gool, L.: ACDC: The adverse conditions dataset with correspondences for semantic driving scene understanding. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 10765--10775 (2021)",
    "hwang2015kaist": r"Hwang, S., Park, J., Kim, N., Choi, Y., Kweon, I.S.: Multispectral pedestrian detection: Benchmark dataset and baseline. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 1037--1045 (2015)",
    "liu2016multispectral": r"Liu, J., Zhang, S., Wang, S., Metaxas, D.N.: Multispectral deep neural networks for pedestrian detection. In: Proceedings of the British Machine Vision Conference (BMVC) (2016)",
    "guan2019illumination": r"Guan, D., Cao, Y., Yang, J., Cao, Y., Yang, M.Y.: Fusion of multispectral data through illumination-aware deep neural networks for pedestrian detection. Inf. Fusion \textbf{50}, 148--157 (2019)",
    "lee2024insanet": r"Lee, S., Kim, T., Shin, J., Kim, N., Choi, Y.: INSANet: Intra-inter spectral attention network for effective feature fusion of multispectral pedestrian detection. Sensors \textbf{24}(4) (2024)",
    "rathinam2024hybrid": r"Rathinam, A., Pauly, L., Shabayek, A.E.R., Rharbaoui, W., Kacem, A., Gaudilli\`ere, V., Aouada, D.: Hybrid attention for robust RGB-T pedestrian detection in real-world conditions. IEEE Robot. Autom. Lett. \textbf{10}(1), 319--326 (2025)",
    "shaik2024iddaw": r"Shaik, F.A., Reddy, A., Billa, N.R., Chaudhary, K., Manchanda, S., Varma, G.: IDD-AW: A benchmark for safe and robust segmentation of drive scenes in unstructured traffic and adverse weather. In: Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), pp. 4614--4623 (2024)",
    "ren2015fasterrcnn": r"Ren, S., He, K., Girshick, R., Sun, J.: Faster R-CNN: Towards real-time object detection with region proposal networks. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 28 (2015)",
    "lin2017focal": r"Lin, T.Y., Goyal, P., Girshick, R., He, K., Doll\'ar, P.: Focal loss for dense object detection. In: Proceedings of the IEEE International Conference on Computer Vision (ICCV), pp. 2980--2988 (2017)",
    "tian2019fcos": r"Tian, Z., Shen, C., Chen, H., He, T.: FCOS: Fully convolutional one-stage object detection. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 9627--9636 (2019)",
    "zhu2021deformable": r"Zhu, X., Su, W., Lu, L., Li, B., Wang, X., Dai, J.: Deformable DETR: Deformable transformers for end-to-end object detection. In: International Conference on Learning Representations (ICLR) (2021)",
    "zhao2024rtdetr": r"Zhao, Y., Lv, W., Xu, S., Wei, J., Wang, G., Dang, Q., Liu, Y., Chen, J.: DETRs beat YOLOs on real-time object detection. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 16965--16974 (2024)",
    "jocher2020yolov5": r"Jocher, G.: Ultralytics YOLOv5. Software, https://github.com/ultralytics/yolov5 (2020). https://doi.org/10.5281/zenodo.3908559",
    "chen2025affnet": r"Chen, Z., Xiang, W., Lin, Z., Yang, K., Liu, Y., Shi, Z.: Alignment-assisted frequency fusion network for RGB-infrared vehicle detection. Neurocomputing \textbf{647}, 130505 (2025)",
    "zhao2026rsdet": r"Zhao, T., Yuan, M., Jiang, F., Wang, N., Wei, X.: Removal then selection: A coarse-to-fine fusion perspective for RGB-infrared object detection. IEEE Trans. Intell. Transp. Syst. \textbf{27}(2), 2504--2519 (2026)",
    "das2023imbalance": r"Das, A., Das, S., Sistu, G., Horgan, J., Bhattacharya, U., Jones, E., Glavin, M., Eising, C.: Revisiting modality imbalance in multimodal pedestrian detection. In: Proceedings of the IEEE International Conference on Image Processing (ICIP), pp. 1755--1759 (2023)",
    "shao2025rscmd": r"Shao, Y., Shi, T.: Representation space constrained learning with modality decoupling for multimodal object detection. arXiv preprint arXiv:2511.15433 (2025)",
    "fang2021cft": r"Fang, Q., Han, D., Wang, Z.: Cross-modality fusion transformer for multispectral object detection. arXiv preprint arXiv:2111.00273 (2021)",
    "jocher2022yolov5": r"Jocher, G., Chaurasia, A., et al.: ultralytics/yolov5: v7.0, YOLOv5 SOTA realtime instance segmentation. Zenodo (2022). https://doi.org/10.5281/zenodo.7347926",
    "jin2026rasmd": r"Jin, Y., Kovac, M., Nalcakan, Y., Park, I., Yeo, S., Ju, H., Kim, S.: RASMD: RGB and SWIR multispectral driving dataset for robust perception in adverse conditions. Inf. Fusion \textbf{128}, 103872 (2026)",
    "solovyev2021wbf": r"Solovyev, R., Wang, W., Gabruseva, T.: Weighted boxes fusion: Ensembling boxes from different object detection models. Image Vis. Comput. \textbf{107}, 104117 (2021)",
    "jin2022darkvision": r"Jin, S., Yu, B., Jing, M., Zhou, Y., Liang, J., Ji, R.: DarkVisionNet: Low-light imaging via RGB-NIR fusion with deep inconsistency prior. In: Proceedings of the AAAI Conference on Artificial Intelligence (2022)",
    "kim2025rgbnir": r"Kim, J., Baek, S.H.: Pixel-aligned RGB-NIR stereo imaging and dataset for robot vision. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (2025)",
    "jin2025pix2next": r"Jin, Y., Park, I., Song, H., Ju, H., Nalcakan, Y., Kim, S.: Pix2Next: Leveraging vision foundation models for RGB to NIR image translation. Technologies \textbf{13}(4), 154 (2025)",
    "bie2026uncertain": r"Bie, Q., Wang, X., Yang, B., Yu, Z., Chen, J., Xu, X.: Robust pedestrian detection with uncertain modality. In: Proceedings of the AAAI Conference on Artificial Intelligence (2026)",
    "bustos2023review": r"Bustos, N., Mashhadi, M., Lai-Yuen, S.K., Sarkar, S., Das, T.K.: A systematic literature review on object detection using near infrared and thermal images. Neurocomputing \textbf{560}, 126804 (2023)",
    "kenk2020dawn": r"Kenk, M.A., Hassaballah, M.: DAWN: Vehicle detection in adverse weather nature dataset. arXiv preprint arXiv:2008.05402 (2020)",
    "mokayed2024nordic": r"Mokayed, H., Saini, R., Adewumi, O., Alkhaled, L., Backe, B., Shivakumara, P., Hagner, O., Hum, Y.C.: Vehicle detection performance in Nordic region. In: Pattern Recognition, ICPR 2024. LNCS, vol. 15322, pp. 62--77. Springer, Cham. https://doi.org/10.1007/978-3-031-78312-8\_5",
    "varma2019idd": r"Varma, G., Subramanian, A., Namboodiri, A., Chandraker, M., Jawahar, C.V.: IDD: A dataset for exploring problems of autonomous navigation in unconstrained environments. In: Proceedings of the IEEE Winter Conference on Applications of Computer Vision (WACV), pp. 1743--1751 (2019)",
    "shaik2024icpr": r"Shaik, F.A., Nagar, S., Maturi, A., Sankhla, H.K., Ghosh, D., Majumdar, A., Vidapanakal, S., Chaudhary, K., Manchanda, S., Varma, G.: ICPR 2024 competition on safe segmentation of drive scenes in unstructured traffic and adverse weather conditions. arXiv preprint arXiv:2409.05327 (2024)",
    "hu2018senet": r"Hu, J., Shen, L., Sun, G.: Squeeze-and-excitation networks. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Salt Lake City, USA, pp. 7132--7141 (2018)",
    "jocher2026yolo26": r"Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F.C., Kalfaoglu, M.E.: Ultralytics YOLO26: Unified real-time end-to-end vision models. arXiv preprint arXiv:2606.03748 (2026)",
    "dai2021acm": r"Dai, Y., Wu, Y., Zhou, F., Barnard, K.: Asymmetric contextual modulation for infrared small target detection. In: Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), pp. 950--959 (2021)",
    "li2023dnanet": r"Li, B., Xiao, C., Wang, L., Wang, Y., Lin, Z., Li, M., An, W., Guo, Y.: Dense nested attention network for infrared small target detection. IEEE Trans. Image Process. \textbf{32}, 1745--1758 (2023)",
    "khan2025dnat": r"Khan, K., Shukla, A., Mukherjee, P., Sharma, M., Singhal, A., Lall, B.: DNAT-Track: Dense nested attention for small-target detection and tracking in MWIR video. In: Proceedings of the 16th Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP). ACM (2025)",
    "woo2018cbam": r"Woo, S., Park, J., Lee, J.Y., Kweon, I.S.: CBAM: Convolutional block attention module. In: Proceedings of the European Conference on Computer Vision (ECCV), pp. 3--19 (2018)",
    "liu2026yoloir": r"Liu, X., Shi, R., Gao, H., Gao, J., Li, X.: An improved algorithm for infrared road object recognition in UAV perspective. Sci. Rep. \textbf{16}, 2377 (2026)",
    "han2025seayolo": r"Han, G., Akilan, T., Senadeera, A.P.: SEA-YOLO: Thermal imaging object detection via spatial edge attention for low-visibility autonomous driving. In: Proceedings of the 3rd Asia Symposium on Image and Graphics (ASIG), pp. 30--40. ACM (2025). https://doi.org/10.1145/3789410.3789415",
    "sadic2025survey": r"Sadic, N.M., Shalaby, W.A., El-Dolil, S., Abd El-Samie, F.E., Dessouky, M.I., Elkaffas, S.M.: Utilization of infrared images for object detection: a survey. J. Opt. \textbf{55}(4), 3039--3046 (2026)",
}

IEEE = {
    "sakaridis2018foggy": r"C. Sakaridis, D. Dai, and L. Van Gool, ``Semantic foggy scene understanding with synthetic data,'' \emph{Int. J. Comput. Vis.}, vol. 126, no. 9, pp. 973--992, 2018.",
    "sakaridis2021acdc": r"C. Sakaridis, D. Dai, and L. Van Gool, ``ACDC: The adverse conditions dataset with correspondences for semantic driving scene understanding,'' in \emph{Proc. IEEE/CVF ICCV}, 2021, pp. 10765--10775.",
    "hwang2015kaist": r"S. Hwang, J. Park, N. Kim, Y. Choi, and I. S. Kweon, ``Multispectral pedestrian detection: Benchmark dataset and baseline,'' in \emph{Proc. IEEE CVPR}, 2015, pp. 1037--1045.",
    "liu2016multispectral": r"J. Liu, S. Zhang, S. Wang, and D. N. Metaxas, ``Multispectral deep neural networks for pedestrian detection,'' in \emph{Proc. BMVC}, 2016.",
    "guan2019illumination": r"D. Guan, Y. Cao, J. Yang, Y. Cao, and M. Y. Yang, ``Fusion of multispectral data through illumination-aware deep neural networks for pedestrian detection,'' \emph{Inf. Fusion}, vol. 50, pp. 148--157, 2019.",
    "lee2024insanet": r"S. Lee, T. Kim, J. Shin, N. Kim, and Y. Choi, ``INSANet: Intra-inter spectral attention network for effective feature fusion of multispectral pedestrian detection,'' \emph{Sensors}, vol. 24, no. 4, 2024.",
    "rathinam2024hybrid": r"A. Rathinam, L. Pauly, A. E. R. Shabayek, W. Rharbaoui, A. Kacem, V. Gaudilli\`ere, and D. Aouada, ``Hybrid attention for robust RGB-T pedestrian detection in real-world conditions,'' \emph{IEEE Robot. Autom. Lett.}, vol. 10, no. 1, pp. 319--326, 2025.",
    "shaik2024iddaw": r"F. A. Shaik, A. Reddy, N. R. Billa, K. Chaudhary, S. Manchanda, and G. Varma, ``IDD-AW: A benchmark for safe and robust segmentation of drive scenes in unstructured traffic and adverse weather,'' in \emph{Proc. IEEE/CVF WACV}, 2024, pp. 4614--4623.",
    "ren2015fasterrcnn": r"S. Ren, K. He, R. Girshick, and J. Sun, ``Faster R-CNN: Towards real-time object detection with region proposal networks,'' in \emph{Proc. NeurIPS}, 2015.",
    "lin2017focal": r"T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Doll\'ar, ``Focal loss for dense object detection,'' in \emph{Proc. IEEE ICCV}, 2017, pp. 2980--2988.",
    "tian2019fcos": r"Z. Tian, C. Shen, H. Chen, and T. He, ``FCOS: Fully convolutional one-stage object detection,'' in \emph{Proc. IEEE/CVF ICCV}, 2019, pp. 9627--9636.",
    "zhu2021deformable": r"X. Zhu, W. Su, L. Lu, B. Li, X. Wang, and J. Dai, ``Deformable DETR: Deformable transformers for end-to-end object detection,'' in \emph{Proc. ICLR}, 2021.",
    "zhao2024rtdetr": r"Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, ``DETRs beat YOLOs on real-time object detection,'' in \emph{Proc. IEEE/CVF CVPR}, 2024, pp. 16965--16974.",
    "jocher2020yolov5": r"G. Jocher, ``Ultralytics YOLOv5,'' 2020, doi: 10.5281/zenodo.3908559.",
    "chen2025affnet": r"Z. Chen, W. Xiang, Z. Lin, K. Yang, Y. Liu, and Z. Shi, ``Alignment-assisted frequency fusion network for RGB-infrared vehicle detection,'' \emph{Neurocomputing}, vol. 647, art. 130505, 2025.",
    "zhao2026rsdet": r"T. Zhao, M. Yuan, F. Jiang, N. Wang, and X. Wei, ``Removal then selection: A coarse-to-fine fusion perspective for RGB-infrared object detection,'' \emph{IEEE Trans. Intell. Transp. Syst.}, vol. 27, no. 2, pp. 2504--2519, 2026.",
    "das2023imbalance": r"A. Das \emph{et al.}, ``Revisiting modality imbalance in multimodal pedestrian detection,'' in \emph{Proc. IEEE ICIP}, 2023, pp. 1755--1759.",
    "shao2025rscmd": r"Y. Shao and T. Shi, ``Representation space constrained learning with modality decoupling for multimodal object detection,'' arXiv:2511.15433, 2025.",
    "fang2021cft": r"Q. Fang, D. Han, and Z. Wang, ``Cross-modality fusion transformer for multispectral object detection,'' arXiv:2111.00273, 2021.",
    "jocher2022yolov5": r"G. Jocher, A. Chaurasia, \emph{et al.}, ``ultralytics/yolov5: v7.0, YOLOv5 SOTA realtime instance segmentation,'' Zenodo, 2022, doi: 10.5281/zenodo.7347926.",
    "jin2026rasmd": r"Y. Jin, M. Kovac, Y. Nalcakan, I. Park, S. Yeo, H. Ju, and S. Kim, ``RASMD: RGB and SWIR multispectral driving dataset for robust perception in adverse conditions,'' \emph{Inf. Fusion}, vol. 128, art. 103872, 2026.",
    "solovyev2021wbf": r"R. Solovyev, W. Wang, and T. Gabruseva, ``Weighted boxes fusion: Ensembling boxes from different object detection models,'' \emph{Image Vis. Comput.}, vol. 107, art. 104117, 2021.",
    "jin2022darkvision": r"S. Jin, B. Yu, M. Jing, Y. Zhou, J. Liang, and R. Ji, ``DarkVisionNet: Low-light imaging via RGB-NIR fusion with deep inconsistency prior,'' in \emph{Proc. AAAI}, 2022.",
    "kim2025rgbnir": r"J. Kim and S.-H. Baek, ``Pixel-aligned RGB-NIR stereo imaging and dataset for robot vision,'' in \emph{Proc. IEEE/CVF CVPR}, 2025.",
    "jin2025pix2next": r"Y. Jin, I. Park, H. Song, H. Ju, Y. Nalcakan, and S. Kim, ``Pix2Next: Leveraging vision foundation models for RGB to NIR image translation,'' \emph{Technologies}, vol. 13, no. 4, art. 154, 2025.",
    "bie2026uncertain": r"Q. Bie, X. Wang, B. Yang, Z. Yu, J. Chen, and X. Xu, ``Robust pedestrian detection with uncertain modality,'' in \emph{Proc. AAAI}, 2026.",
    "bustos2023review": r"N. Bustos, M. Mashhadi, S. K. Lai-Yuen, S. Sarkar, and T. K. Das, ``A systematic literature review on object detection using near infrared and thermal images,'' \emph{Neurocomputing}, vol. 560, art. 126804, 2023.",
    "kenk2020dawn": r"M. A. Kenk and M. Hassaballah, ``DAWN: Vehicle detection in adverse weather nature dataset,'' arXiv:2008.05402, 2020.",
    "mokayed2024nordic": r"H. Mokayed \emph{et al.}, ``Vehicle detection performance in Nordic region,'' in \emph{Proc. ICPR 2024}, LNCS vol. 15322, pp. 62--77.",
    "varma2019idd": r"G. Varma, A. Subramanian, A. Namboodiri, M. Chandraker, and C. V. Jawahar, ``IDD: A dataset for exploring problems of autonomous navigation in unconstrained environments,'' in \emph{Proc. IEEE WACV}, 2019, pp. 1743--1751.",
    "shaik2024icpr": r"F. A. Shaik \emph{et al.}, ``ICPR 2024 competition on safe segmentation of drive scenes in unstructured traffic and adverse weather conditions,'' arXiv:2409.05327, 2024.",
    "hu2018senet": r"J. Hu, L. Shen, and G. Sun, ``Squeeze-and-excitation networks,'' in \emph{Proc. IEEE CVPR}, 2018, pp. 7132--7141.",
    "jocher2026yolo26": r"G. Jocher, J. Qiu, M. Liu, S. Lyu, F. C. Akyon, and M. E. Kalfaoglu, ``Ultralytics YOLO26: Unified real-time end-to-end vision models,'' arXiv:2606.03748, 2026.",
    "dai2021acm": r"Y. Dai, Y. Wu, F. Zhou, and K. Barnard, ``Asymmetric contextual modulation for infrared small target detection,'' in \emph{Proc. IEEE/CVF WACV}, 2021, pp. 950--959.",
    "li2023dnanet": r"B. Li \emph{et al.}, ``Dense nested attention network for infrared small target detection,'' \emph{IEEE Trans. Image Process.}, vol. 32, pp. 1745--1758, 2023.",
    "khan2025dnat": r"K. Khan, A. Shukla, P. Mukherjee, M. Sharma, A. Singhal, and B. Lall, ``DNAT-Track: Dense nested attention for small-target detection and tracking in MWIR video,'' in \emph{Proc. ICVGIP}, 2025.",
    "woo2018cbam": r"S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, ``CBAM: Convolutional block attention module,'' in \emph{Proc. ECCV}, 2018, pp. 3--19.",
    "liu2026yoloir": r"X. Liu, R. Shi, H. Gao, J. Gao, and X. Li, ``An improved algorithm for infrared road object recognition in UAV perspective,'' \emph{Sci. Rep.}, vol. 16, art. 2377, 2026.",
    "han2025seayolo": r"G. Han, T. Akilan, and A. P. Senadeera, ``SEA-YOLO: Thermal imaging object detection via spatial edge attention for low-visibility autonomous driving,'' in \emph{Proc. 3rd Asia Symp. Image Graph. (ASIG)}, 2025, pp. 30--40.",
    "sadic2025survey": r"N. M. Sadic, W. A. Shalaby, S. El-Dolil, F. E. Abd El-Samie, M. I. Dessouky, and S. M. Elkaffas, ``Utilization of infrared images for object detection: A survey,'' \emph{J. Opt.}, vol. 55, no. 4, pp. 3039--3046, 2026.",
}


def main(path, style):
    entries = {"springer": SPRINGER, "ieee": IEEE}[style]
    tex = open(path).read()
    order = []
    for grp in re.findall(r"\\cite\{([^}]*)\}", tex.split("%%BIBLIOGRAPHY%%")[0]):
        for k in (x.strip() for x in grp.split(",")):
            if k not in order:
                order.append(k)
    missing = [k for k in order if k not in entries]
    if missing:
        sys.exit(f"missing bibliography entries: {missing}")
    body = "\n\n".join(rf"\bibitem{{{k}}}" + "\n" + entries[k] for k in order)
    bib = f"\\begin{{thebibliography}}{{{len(order)}}}\n\n{body}\n\n\\end{{thebibliography}}"
    if "%%BIBLIOGRAPHY%%" in tex:
        tex = tex.replace("%%BIBLIOGRAPHY%%", bib)
    else:
        tex = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", lambda m: bib, tex, flags=re.S)
    open(path, "w").write(tex)
    print(f"{len(order)} references in citation order")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
