#include <vector>
#include <random>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <iostream>

class MarkovUrbanDynamics {
public:
    MarkovUrbanDynamics(
    const std::vector<std::vector<std::pair<int,double>>>& sparse_adj,
    const std::vector<int>& phi_max_input,
    const std::vector<int>& theta_base_input,
    const std::vector<int>& d_max_input,
    const std::vector<double>& max_velocity,
    int N_agents,
    int N_simulation_steps
    )
        : S(static_cast<int>(sparse_adj.size())), // Initialize S IMMEDIATELY
        N(N_agents),
        N_steps(N_simulation_steps),
        phi_max(phi_max_input),
        theta_base(theta_base_input),
        d_max(d_max_input),
        max_out(phi_max_input),
        max_in(theta_base_input),
        agent_count(sparse_adj.size(), 0), // Use sparse_adj.size() to be safe
        rng(std::random_device{}()),
        uniform01(0.0, 1.0)
    {
        // Now S is already set to the correct value before this code runs
        buildTransitionStructureSparse(sparse_adj, max_velocity);
        initializeAgents();
        street_order.resize(S);
        std::iota(street_order.begin(), street_order.end(), 0);
    }

    void step() {
        std::vector<int> outgoing_used(S, 0);
        std::vector<int> incoming_used(S, 0);
        std::vector<int> new_agent_count(S, 0);

        // ---- NEW: shuffle streets each time step ----
        std::shuffle(street_order.begin(), street_order.end(), rng);
        // ---------------------------------------------

        for (int idx = 0; idx < S; ++idx) {

            int i = street_order[idx];   // process streets in random order

            int agents_here = agent_count[i];

            for (int k = 0; k < agents_here; ++k) {

                if (outgoing_used[i] >= max_out[i]) {
                    new_agent_count[i]++;
                    continue;
                }

                int next = sampleNextNode(i);

                if (incoming_used[next] >= max_in[next]) {
                    new_agent_count[i]++;
                } else {
                    outgoing_used[i]++;
                    incoming_used[next]++;
                    new_agent_count[next]++;
                }
            }
        }

    agent_count.swap(new_agent_count);

    // ----- UPDATE CAPACITIES FOR NEXT STEP -----
    for (int i = 0; i < S; ++i) {

        // outflow capacity is fixed constant
        max_out[i] = phi_max[i];

        // ingoing capacity depends on current density
        if (agent_count[i] > d_max[i])
            max_in[i] = 0;
        else
            max_in[i] = theta_base[i];
    }
    // -------------------------------------------

}

    const std::vector<int>& getAgentDistribution() const {
        return agent_count;
    }

    void buildTransitionStructureSparse(
    const std::vector<std::vector<std::pair<int,double>>>& adj,
    const std::vector<double>& v)
    {
        S = adj.size();
        neighbors.resize(S);
        cumulative_probs.resize(S);

        for(int i=0;i<S;++i){
            std::vector<int> neigh;
            std::vector<double> probs;

            for(auto& p : adj[i]){
                int j = p.first;
                double aij = p.second;
                double pij = aij * std::sqrt(v[i]*v[j]);
                neigh.push_back(j);
                probs.push_back(pij);
            }

            double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
            for(auto& p : probs) p/=sum;

            std::vector<double> cum(probs.size());
            std::partial_sum(probs.begin(), probs.end(), cum.begin());

            neighbors[i] = std::move(neigh);
            cumulative_probs[i] = std::move(cum);
        }
    }

private:
    private:
    int S; // Move this to the top of the private section
    int N;
    int N_steps;

    std::vector<int> phi_max;      // constant outflow caps
    std::vector<int> theta_base;   // allowed inflow when not jammed
    std::vector<int> d_max;        // density thresholds

    std::vector<int> max_out;      // current capacities (mutable)
    std::vector<int> max_in;


    std::vector<int> agent_count;

    std::vector<std::vector<int>> neighbors;         // neighbors[i] = list of streets reachable from i
    std::vector<std::vector<double>> cumulative_probs;  // cumulative probabilities for sampling


    std::mt19937 rng;
    std::uniform_real_distribution<double> uniform01;

    std::vector<int> street_order;  // for shuffling streets each time step



    int sampleNextNode(int i) {
        if (neighbors[i].empty()) return i; // Stay put if no neighbors
        
        const auto& cum = cumulative_probs[i];
        double r = uniform01(rng);
        auto it = std::lower_bound(cum.begin(), cum.end(), r);
        
        // Safety check: ensure we don't go out of bounds
        int index = std::distance(cum.begin(), it);
        if (index >= neighbors[i].size()) index = neighbors[i].size() - 1;

        return neighbors[i][index];
    }

    void initializeAgents() {
        std::uniform_int_distribution<int> node_dist(0, S - 1);

        for (int k = 0; k < N; ++k) {
            int node = node_dist(rng);
            agent_count[node]++;
        }
    }


};

// ---------- TEST PROGRAM ------------

#include <fstream>
#include <sstream>
#include <string>
#include <tuple>

// Sparse adjacency loader
std::vector<std::vector<std::pair<int,double>>> readSparseAdjacencyCSV(const std::string& filename, int& S_out) {
    std::ifstream in(filename);
    if (!in) throw std::runtime_error("Cannot open " + filename);

    std::string line;
    int max_index = -1;

    std::vector<std::tuple<int,int,double>> entries;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        int i,j;
        double w;

        std::getline(ss, token, ','); i = std::stoi(token);
        std::getline(ss, token, ','); j = std::stoi(token);
        std::getline(ss, token, ','); w = std::stod(token);

        entries.push_back({i,j,w});
        if(i>max_index) max_index=i;
        if(j>max_index) max_index=j;
    }

    S_out = max_index+1;
    std::vector<std::vector<std::pair<int,double>>> adj(S_out);

    for(auto& e : entries){
        int i,j; double w;
        std::tie(i,j,w) = e;
        adj[i].push_back({j,w});
    }

    return adj;
}

// Vector loader
template<typename T>
std::vector<T> readVectorCSV(const std::string& filename) {
    std::ifstream in(filename);
    if (!in) throw std::runtime_error("Cannot open " + filename);

    std::vector<T> v;
    std::string line;
    while(std::getline(in,line)){
        if(line.empty()) continue;
        v.push_back(static_cast<T>(std::stod(line)));
    }
    return v;
}


int main(int argc, char* argv[]){
    
    int S; // number of streets (nodes)
    int N = std::stoi(argv[1]);
    int N_steps = std::stoi(argv[2]);

    try{
        auto phi_max    = readVectorCSV<int>("phi_max.csv");
        auto theta_base = readVectorCSV<int>("theta_base.csv");
        auto d_max      = readVectorCSV<int>("d_max.csv");
        auto velocities = readVectorCSV<double>("velocity.csv");
        auto sparseAdj = readSparseAdjacencyCSV("adj.csv", S);

        std::cout << "Reading files...\n";
        std::cout << "S detected = " << S << std::endl;

        std::cout << "phi_max size = " << phi_max.size() << std::endl;
        std::cout << "theta_base size = " << theta_base.size() << std::endl;
        std::cout << "d_max size = " << d_max.size() << std::endl;
        std::cout << "velocities size = " << velocities.size() << std::endl;

        MarkovUrbanDynamics sim(sparseAdj, phi_max, theta_base, d_max, velocities, N, N_steps);

        //sim.buildTransitionStructureSparse(sparseAdj, velocities);

        for(int t=0;t<N_steps;++t){
            sim.step();
            if(t%1==0){
                std::cout<<"Step "<<t<<": ";
                const auto& d = sim.getAgentDistribution();
                for(int x:d) std::cout<<x<<" ";
                std::cout<<"\n";
            }
        }

        // save final distribution to file
        std::ofstream out("final_distribution.csv");
        if(!out){
            std::cerr<<"Error: Cannot open final_distribution.csv for writing\n";
            return 1;
        }
        const auto& final_dist = sim.getAgentDistribution();
        for(int x : final_dist){
            out << x << "\n";
        }

    }catch(const std::exception& e){
        std::cerr<<"Error: "<<e.what()<<"\n";
        return 1;
    }

    return 0;
}

