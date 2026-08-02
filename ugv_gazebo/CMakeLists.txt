cmake_minimum_required(VERSION 3.5)

project(ugv_gazebo)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)

install(DIRECTORY rviz launch worlds models param maps meshes urdf worlds2 worlds_kn worlds_neg config
    DESTINATION share/${PROJECT_NAME}
)
install(PROGRAMS

  DESTINATION lib/${PROJECT_NAME}
)

ament_export_dependencies(ament_cmake)
ament_export_dependencies(ament_cmake_python)
ament_export_dependencies(rosidl_default_generators)

ament_package()

