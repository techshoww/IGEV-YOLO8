tar -cf iter_c0.tar c0_*.npy
tar -cf iter_c1.tar c1_*.npy
tar -cf iter_c2.tar c2_*.npy
tar -cf iter_net.tar net_*.npy
tar -cf iter_disp.tar disp_*.npy
tar -cf geo_volume.tar geo_volume_*.npy
tar -cf disp.tar up_disp_*.npy
tar -cf mask_feat_4.tar up_mask_feat_4_*.npy
tar -cf stem_2x.tar up_stem_2x_*.npy

rm c0_*.npy c1_*.npy c2_*.npy net_*.npy disp_*.npy geo_volume_*.npy up_disp_*.npy up_mask_feat_4_*.npy up_stem_2x_*.npy
