#include <iostream>
#include <cmath>

#include <Eigen/Dense>

#include "lie_groups/so2.hpp"
#include "lie_groups/so3.hpp"
#include "lie_groups/se2.hpp"
#include "lie_groups/se3.hpp"
#include "lie_groups/sonxrn.hpp"

using namespace lie_groups;
using namespace Eigen;

int main()
{

  SO3d R((Vector3d() << M_PI/4.0, 0.0, 0.0).finished());
  std::cout << R.matrix() << "\n";
  std::cout << R.mem().w() << "\n" << R.mem().vec() << "\n";

  Quaterniond q(0.0, 1.0, 0.0, 0.0);
  SO3d R_tr = SO3d(q)*R;
  std::cout << R_tr.matrix() << "\n";
  std::cout << R_tr.mem().w() << "\n" << R_tr.mem().vec() << "\n";

  return 0;
}