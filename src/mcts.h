#pragma once

#include <algorithm>
#include <assert.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdio.h>
#include <string.h>
#include <string>
#include <vector>
#include <cstdlib>
#include <time.h>
#include <assert.h>
#include <algorithm>
#include <set>
#include <map>
#include <unordered_map>

#include <memory>
#include "config.h"
#include "model_obj.h"
#include "cost.h"
#include "clip.h"

namespace coacd
{

  constexpr int MCTS_RANDOM_CUT = 1;

  void ComputeAxesAlignedClippingPlanes(Model &m, const int mcts_nodes, vector<Plane> &planes, bool shuffle = false);

  struct PartMesh;

  // Cached deterministic MCTS_RANDOM_CUT best split for an immutable PartMesh.
  // Populated lazily on first rollout evaluation of this mesh.
  struct RolloutCut
  {
    bool computed = false;
    bool has_planes = false;
    Plane bestplane;
    std::shared_ptr<PartMesh> pos_mesh;
    std::shared_ptr<PartMesh> neg_mesh;
    double cost_pos = 0;
    double cost_neg = 0;
  };

  struct PartMesh
  {
    Model mesh;
    RolloutCut rollout;
  };

  class Part
  {
  public:
    Params params;
    std::shared_ptr<PartMesh> mesh_ptr;
    int next_choice;
    vector<Plane> available_moves;

    Part(Params _params, Model mesh);
    Part(Params _params, std::shared_ptr<PartMesh> _mesh_ptr);
    Part(const Part &) = default;
    Part(Part &&) = default;
    Part &operator=(const Part &) = default;
    Part &operator=(Part &&) = default;
    Plane get_one_move();
  };

  double ComputeReward(Params &params, double meshCH_v, vector<double> &current_costs, vector<Part> &current_parts, int &worst_part_idx, double ori_mesh_area, double ori_mesh_volume);

  class State
  {
  public:
    double terminal_threshold;
    pair<Plane, int> current_value;
    double current_cost;
    double current_score;
    int current_round;
    double ori_mesh_area;
    double ori_mesh_volume;
    double ori_meshCH_volume;
    vector<double> current_costs;
    vector<Part> current_parts;
    int worst_part_idx;
    Params params;

    State();
    State(Params _params);
    State(Params _params, Model &_initial_part);
    State(Params _params, vector<double> &&_current_costs, vector<Part> &&_current_parts, const State &parent);
    State(Params _params, const vector<double> &_current_costs, const vector<Part> &_current_parts, const State &parent);

    State(const State &) = default;
    State(State &&) = default;
    State &operator=(const State &) = default;
    State &operator=(State &&) = default;

    void set_current_value(pair<Plane, int> value);
    pair<Plane, int> get_current_value();
    void set_current_round(int round);
    int get_current_round();
    bool is_terminal();
    double compute_reward();
    Plane one_move(int worst_part_idx);
    State get_next_state_with_random_choice();
  };

  class Node
  {
  public:
    int idx;
    vector<Node *> children;

    int visit_times;
    double quality_value;

    State *state;

    Params params;
    Node *parent;

    Node(Params _params);
    ~Node();
    Node operator=(const Node &_node);
    void set_state(State _state);
    State *get_state();
    void set_parent(Node *_parent);
    Node *get_parent();
    vector<Node *> get_children();
    double get_visit_times();
    void set_visit_times(double _visit_times);
    void visit_times_add_one();
    void set_quality_value(double _quality_value);
    double get_quality_value();
    void quality_value_add_n(double n);
    bool is_all_expand();
    void add_child(Node *sub_node);
  };

  Node *tree_policy(Node *node, double initial_cost, bool &flag);
  double default_policy(Node *node, Params &params, vector<Plane> &current_path);
  Node *expand(Node *node);
  Node *best_child(Node *node, bool is_exploration, double initial_cost = 0.1);
  void backup(Node *node, double reward, vector<Plane> &current_path, vector<Plane> &best_path);
  Node *MonteCarloTreeSearch(Params &params, Node *node, vector<Plane> &best_path);

  bool clip_by_path(Model &m, double &final_cost, Params &params, Plane &first_plane, vector<Plane> &best_path);
  bool TernaryMCTS(Model &m, Params &params, Plane &bestplane, vector<Plane> &best_path, double best_cost, bool mode = 1, double epsilon = 0.0001);
  void RefineMCTS(Model &m, Params &params, Plane &bestplane, vector<Plane> &best_path, double best_cost, double epsilon = 0.0001);
  void ComputeAxesAlignedClippingPlanes(Model &m, const int mcts_nodes, vector<Plane> &planes, bool shuffle);
  bool ComputeBestRvClippingPlane(Model &m, Params &params, vector<Plane> &planes, Plane &bestplane, double &bestcost);
  double ComputeReward(Params &params, double meshCH_v, vector<double> &current_costs, vector<Part> &current_parts, int &worst_part_idx, double ori_mesh_area, double ori_mesh_volume);
  void free_tree(Node *root, int idx);
}