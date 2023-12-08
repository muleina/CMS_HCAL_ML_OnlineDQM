# CMS_HCAL_ML_OnlineDQM (Workgroup resource sharing repository)
 Machine learning for online-DQM-HCAL monitoring 

 ## Root TH3 file (generated using HcalAnalyzer) to numpy conversion for the ML HCAL DQM Digiopccupancy  
 Example 
 
    # set file path
    filepath = r"..\data\HBHE\Run355456__hehb_cut20fc__depth.root" # change path to your local path
    
    # with plots
    TH3Obj_np, run_ls_lumi_df, meta_data = rootfile_loader(filepath, depth_size=7, isrun_setting=True, isplot=True) # change depth_size according to the included number of hist3d_depthX histograms in the root file

    # or without plots, faster processing
    TH3Obj_np, run_ls_lumi_df, meta_data = rootfile_loader(file path, depth_size=7, isrun_setting=True, isplot=False)

## results

![Extracted digi-occupancy histogram maps per depth](./results/screenshot_Run355456__hehb_cut20fc__depth.png)
![Extracted number of events per lumisection](./results/NumEvents_Run355456__hehb_cut20fc__depth.png)
