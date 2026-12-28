import React from 'react';
import { Shield, History, Info, Activity, HelpCircle, BarChart3 } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, backendStatus }) {
  const navItems = [
    { id: 'dashboard', label: 'Dashboard' },
    { id: 'analyze', label: 'Analyze' },
    { id: 'datascience', label: 'Data Science', icon: BarChart3, iconColor: 'text-indigo-400' },
    { id: 'history', label: 'History', icon: History },
    { id: 'quiz', label: 'Radar Quiz', icon: HelpCircle, iconColor: 'text-purple-400' },
    { id: 'about', label: 'About', icon: Info },
  ];

  return (
    <header className="sticky top-0 z-50 backdrop-blur-md bg-[#070b14]/85 border-b border-slate-800/80">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        {/* Brand */}
        <div
          onClick={() => setActiveTab('dashboard')}
          className="flex items-center space-x-3 cursor-pointer group"
        >
          <div className="relative">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-blue-600 via-indigo-600 to-purple-600 flex items-center justify-center shadow-lg shadow-blue-500/25 group-hover:scale-105 transition-transform duration-200">
              <Shield className="w-5 h-5 text-white" />
            </div>
            <div className="absolute -top-1 -right-1 w-3 h-3 bg-emerald-500 rounded-full border-2 border-[#070b14] animate-ping" />
            <div className="absolute -top-1 -right-1 w-3 h-3 bg-emerald-500 rounded-full border-2 border-[#070b14]" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-lg font-bold tracking-tight text-white group-hover:text-blue-400 transition-colors">
                ScamInvestigation <span className="text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-purple-400">AI</span>
              </span>
            </div>
            <span className="text-[11px] font-medium text-slate-400 block tracking-wider uppercase">
              Detect • Explain • Protect
            </span>
          </div>
        </div>

        {/* Desktop Navigation */}
        <nav className="hidden lg:flex items-center space-x-1 bg-slate-900/60 p-1.5 rounded-xl border border-slate-800">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`px-3.5 py-1.5 rounded-lg text-sm font-medium transition-all flex items-center space-x-1.5 ${
                  activeTab === item.id
                    ? 'bg-blue-600/20 text-blue-400 border border-blue-500/30 shadow-sm'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/60'
                }`}
              >
                {Icon && <Icon className={`w-4 h-4 ${item.iconColor || ''}`} />}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Status Indicator & Profile */}
        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2 px-3 py-1.5 rounded-full bg-slate-900/80 border border-slate-800 text-xs text-slate-300 shadow-inner">
            <span
              className={`w-2 h-2 rounded-full ${
                backendStatus?.online
                  ? 'bg-emerald-400 animate-pulse'
                  : backendStatus?.waking
                  ? 'bg-blue-400 animate-ping'
                  : 'bg-amber-400'
              }`}
            />
            <span
              className={`hidden sm:inline font-medium ${
                backendStatus?.online
                  ? 'text-emerald-400'
                  : backendStatus?.waking
                  ? 'text-blue-300'
                  : 'text-amber-300'
              }`}
            >
              {backendStatus?.online
                ? backendStatus?.active_capabilities?.sms_ml_artifact_present
                  ? 'ML + AI Backend Active'
                  : 'Backend Active'
                : backendStatus?.waking
                ? 'Waking ML Backend...'
                : 'Offline Safe Mode'}
            </span>
            <span className="sm:hidden font-medium text-emerald-400">
              {backendStatus?.online ? 'Online' : backendStatus?.waking ? 'Waking' : 'Offline'}
            </span>
          </div>

          <div className="w-8 h-8 rounded-full bg-gradient-to-br from-slate-700 to-slate-800 border border-slate-700 flex items-center justify-center text-slate-300">
            <Activity className="w-4 h-4 text-blue-400" />
          </div>
        </div>
      </div>

      {/* Responsive Mobile Navigation */}
      <nav className="lg:hidden flex items-center gap-1 px-3 pb-2.5 overflow-x-auto no-scrollbar">
        {navItems.map((item) => (
          <button
            key={item.id}
            onClick={() => setActiveTab(item.id)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
              activeTab === item.id
                ? 'bg-blue-600/20 text-blue-400 border border-blue-500/30'
                : 'text-slate-400 hover:text-white bg-slate-900/50 border border-slate-800/70'
            }`}
          >
            {item.label}
          </button>
        ))}
      </nav>
    </header>
  );
}
