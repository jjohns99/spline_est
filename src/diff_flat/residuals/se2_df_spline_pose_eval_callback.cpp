#include "diff_flat/residuals/se2_df_spline_pose_eval_callback.h"

namespace diff_flat
{

SE2DFSplinePoseEvalCallback::SE2DFSplinePoseEvalCallback(std::vector<double> t_pre_eval, std::shared_ptr<SplineT> spl) :
  t_pre_eval_{t_pre_eval}, spline_{spl}
{}

void SE2DFSplinePoseEvalCallback::PrepareForEvaluation(bool evaluate_jacobians, bool new_evaluation_point)
{
  // if(new_evaluation_point)
  // {
  if(evaluate_jacobians)
    spline_->pre_eval(t_pre_eval_, true, true, false, true, true, false);
  else
    spline_->pre_eval(t_pre_eval_, true, true, false, false, false, false);
  // } 
}

} // namespace diff_flat