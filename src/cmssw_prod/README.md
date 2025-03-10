# CMSSW PRODUCTION INTEGRATION

This code section provides the end-to-end ONNX model generation of the GraphSTAD models for the Online-DQM of the CMSSW production ([cmssw ml pull](https://github.com/cms-sw/cmssw/pull/42212)).
 
 The ONNX model generation includes two steps: 
   
   1) Model modulization (wrapping): converts all necessary pre- and post-processing modules into ONNX-compatible format and integrates them into the AD model.
   2) CMSSW ONNX generation: generate the ONNX from the modulized model and inference testing to compare the conversion accuracy.

 The generation can be done in two ways:
   1) Two-Steps Approach: modulization and ONNX generation in two separate script execution
      
     python model_modulized_exporter.py -mt DQM_AD_ONLINE -md HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB/model/he_m_5_is_minmax_ns_1 -ms GraphSTAD_RIN_DC__CNNRNNAE_MultiDim_SPATIAL_HE -kd "{\"sys_sel\": \"hhbhehohfe\", \"year\":2022, \"mapnorm_mode\":\"vars_prod\",\"normalizer_vars\":[\"NumEvents\"],\"scale_norm_depth\":1}" -save

   The above script generates a modulized model with a time of generation tag in the filename. It also generates the ONNX script command for step two.
   
     python cmssw_onnx_exporter.py -mode e_s -pd HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB/model/he_m_5_is_minmax_ns_1/prod_models/DQM_AD_ONLINE_m5 -ms GraphSTAD_RIN_DC__CNNRNNAE_MultiDim_SPATIAL_HE_v02_07_2025_13h49

   The above script generates and saves the ONNX model.

   2) Single-Steps Approach: modulization and ONNX generation in one script execution using -onnx flag.
   
     python model_modulized_exporter.py -mt DQM_AD_ONLINE -md HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB/model/he_m_5_is_minmax_ns_1 -ms GraphSTAD_RIN_DC__CNNRNNAE_MultiDim_SPATIAL_HE -kd "{\"sys_sel\": \"hhbhehohfe\", \"year\":2022, \"mapnorm_mode\":\"vars_prod\",\"normalizer_vars\":[\"NumEvents\"],\"scale_norm_depth\":1}" -save -onnx

   The above script generates a modulized model with a time of generation tag in the filename. It generates the ONNX model directly.
